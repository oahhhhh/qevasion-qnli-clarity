"""Fit on training groups only. Report held-out results after selecting C and weighting."""
import os
for name in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
import re,json,random,time,sys
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, f1_score
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'结果'
CACHE=ROOT/'缓存'
cfg=json.loads((ROOT/'代码'/'config.json').read_text(encoding='utf8'))
S=cfg['seed']
np.random.seed(S)
random.seed(S)
scores,search,records=[],[],[]
stats={}

def read(task):
    a,b=[pd.read_csv(OUT/f'{task}_{k}.csv',keep_default_na=False) for k in ('train','test')]
    data=pd.concat([a,b],ignore_index=True)
    held=np.arange(len(a),len(data))
    train=a.index[~a.group.isin(b.group)].to_numpy()
    # Split by interview URL or normalized question, never at the row level.
    split=StratifiedGroupKFold(cfg['validation_folds'],shuffle=True,random_state=S)
    i,j=next(split.split(train,a.label.iloc[train],a.group.iloc[train]))
    learn,dev=train[i],train[j]
    for x,y in ((learn,dev),(train,held)):
        assert not set(data.group[x])&set(data.group[y])
        assert not set(zip(data.text_a[x],data.text_b[x]))&set(zip(data.text_a[y],data.text_b[y]))
    data['role']='excluded'
    for ids,name in ((learn,'fit'),(dev,'dev'),(held,'test')):data.loc[ids,'role']=name
    data[['id','role']].to_csv(OUT/f'{task}_split.csv',index=False)
    return data,learn,dev,train,held

def pair(u,v):
    return np.column_stack([u,v,abs(u-v),u*v])

def cues(q,a):
    qt,at=[s.lower().replace('’',"'") for s in [q,a]]
    tokens=lambda s:set(re.findall(r"[a-z0-9]+",s))-ENGLISH_STOP_WORDS
    u,v=tokens(qt),tokens(at)
    count=len(u&v)
    patterns=[r"^(?:well[,.:]?\s*)?(?:yes|no|sure|absolutely|correct)\b",
              r"\b(?:i|we) (?:don'?t know|have no idea|can'?t say|am not sure)\b",
              r"\b(?:not going to|won't|cannot|can't|no comment|decline to)\b",
              r"\b(?:you mean|what do you|could you|repeat the|which one)\b"]
    return [np.log1p(len(q.split())),np.log1p(len(a.split())),np.log1p(a.count('?')),
            count/max(1,len(u)),count/max(1,len(u|v)),
            int(bool(re.search(r'\d',at))),int(at.rstrip().endswith('?')),
            *[int(bool(re.search(p,at.strip()))) for p in patterns]]

def features(task,d):
    ar=np.load(CACHE/f'{task}.npz')
    assert np.array_equal(ar['ids'],d.id)
    Q,A,B=(ar[k] for k in ['q','first','best'])
    raw=np.array([cues(q,a) for q,a in zip(d.text_a,d.text_b)])
    extra=np.column_stack([raw,(Q*A).sum(1),(Q*B).sum(1)])
    return {'mini':pair(Q,A),'window':pair(Q,B),'extra':extra,
            'text':(d.text_a+' __ans__ '+d.text_b).to_numpy()}

def make(name,fea,train,test):
    if name.startswith('tf'):
        n=1 if name=='tf1' else 2
        vec=TfidfVectorizer(ngram_range=(1,n),max_features=cfg['max_features'],min_df=cfg['min_df'],
                            sublinear_tf=True,lowercase=True,norm='l2')
        return vec.fit_transform(fea['text'][train]),vec.transform(fea['text'][test]),vec
    if name in ['mini','window']:
        return fea[name][train],fea[name][test],None
    key='mini' if name=='cue' else 'window'
    # Standardize only on the fit split. Keep the semantic block and cues at comparable scales.
    scaler=StandardScaler().fit(fea['extra'][train])
    def transform(rows):
        # The prefix-only control never sees the best-window cosine.
        v=scaler.transform(fea['extra'][rows]).clip(-4,4)
        if key=='mini':v=v[:,:-1]
        return np.column_stack([fea[key][rows],0.25*v])
    return transform(train),transform(test),scaler

def fit(x,y,param):
    c,wt=param
    model=LogisticRegression(C=c,class_weight=wt,random_state=S,solver=cfg['solver'],
                             tol=cfg['tol'],max_iter=cfg['max_iter'])
    return model.fit(x,y)

def probs(model,x,labels):
    return model.predict_proba(x)[:,[list(model.classes_).index(c) for c in labels]]

def evaluate(task,name,ids,gold,p,labels,params=None):
    gold=np.array(gold)
    pred=np.array(labels)[p.argmax(1)]
    assert np.allclose(p.sum(1),1)
    for i,key in enumerate(ids):
        records.append(dict(task=task,model=name,id=key,gold=gold[i],prediction=pred[i],
                       **{'p_'+v:float(z) for v,z in zip(labels,p[i])}))
    use=gold!=''
    y,t=gold[use],pred[use]
    report=classification_report(y,t,labels=labels,output_dict=True,zero_division=0)
    mat=confusion_matrix(y,t,labels=labels)
    avg=report['macro avg']
    summary={'task':task,'model':name,'n':len(y),'accuracy':accuracy_score(y,t),
             'macro_p':avg['precision'],'macro_r':avg['recall'],'macro_f1':avg['f1-score'],**(params or {})}
    scores.append(summary)
    stats[task+'_'+name]={**summary,'labels':labels,'matrix':mat.tolist(),'class_report':report}
    print(f"{task:6} {name:10} N={len(y):5} Acc={summary['accuracy']:.4f} Macro-F1={summary['macro_f1']:.4f}",flush=True)

def run(task,source=None):
    d,tr,va,train,te=read(task)
    labels=cfg[task]
    y=d.label.to_numpy()
    ids=d.id[te].to_numpy()
    print(task,'fit/dev/refit/test:',len(tr),len(va),len(train),len(te),flush=True)
    fea=features(task,d)
    if task=='qn':
        m,sc=source
        # Same prefix and 12 scalar features as the source model; do not refit this scaler.
        x=np.column_stack([fea['mini'][te],.25*sc.transform(fea['extra'][te])[:,:-1].clip(-4,4)])
        p=probs(m,x,cfg['qe'])
        # Explicit reply is the only source event mapped to answer containment.
        evaluate(task,'direct',ids,y[te],np.column_stack([p[:,0],p[:,1]+p[:,2]]),labels)
    prior=np.zeros((len(te),len(labels)))
    prior[:,labels.index(Counter(y[train]).most_common(1)[0][0])]=1.
    evaluate(task,'majority',ids,y[te],prior,labels)
    keep=None
    names=['tf1','tf2','mini','window','cue','improved'] if task=='qe' else ['tf1','tf2','mini','cue','improved']
    for name in names:
        start=time.perf_counter()
        xd,xv,_=make(name,fea,tr,va)
        trials=[]
        for C in cfg['C']:
            for wt in [None,'balanced']:
                clf=fit(xd,y[tr],(C,wt))
                val=f1_score(y[va],clf.predict(xv),average='macro',labels=labels,zero_division=0)
                trials.append((val,C,wt))
                search.append(dict(task=task,model=name,C=C,weight=wt or 'none',dev_f1=val))
        score,c,wt=max(trials,key=lambda v:v[0])
        xs,xt,z=make(name,fea,train,te)
        t=time.perf_counter()
        model=fit(xs,y[train],(c,wt))
        pp=probs(model,xt,labels)
        settings=dict(dev_f1=score,C=c,weight=wt or 'none',dim=xs.shape[1],iters=int(model.n_iter_[0]),
                      final_seconds=time.perf_counter()-t,search_refit_seconds=time.perf_counter()-start)
        evaluate(task,name,ids,y[te],pp,labels,settings)
        if task=='qe' and name in ['tf1','tf2']:
            coef=[]
            terms=z.get_feature_names_out()
            for cat,w in zip(model.classes_,model.coef_):
                for idx in w.argsort()[-20:][::-1]:coef.append([cat,terms[idx],w[idx]])
            pd.DataFrame(coef,columns=['label','feature','weight']).to_csv(OUT/f'{name}_words.csv',index=False)
        if name=='cue':
            keep=(model,z)
            if task=='qe':
                fine=d.evasion_label.to_numpy()
                assert set(fine[train])==set(cfg['fine'])
                nine=fit(xs,fine[train],(c,wt))
                votes=d.loc[te,['annotator1','annotator2','annotator3']].values
                def majority(row):
                    lab,n=Counter(row).most_common(1)[0]
                    return lab if n>=2 else ''
                ref=[majority(row) for row in votes]
                evaluate('fine','cue',ids,ref,probs(nine,xt,cfg['fine']),cfg['fine'])
    return keep

def main():
    start=time.perf_counter()
    source=run('qe')
    run('qn',source)
    pd.DataFrame(scores).to_csv(OUT/'metrics.csv',index=False)
    pd.DataFrame(search).to_csv(OUT/'validation.csv',index=False)
    pd.DataFrame(records).to_csv(OUT/'predictions.csv',index=False)
    (OUT/'metrics.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf8')
    print('Total fitting and evaluation seconds',round(time.perf_counter()-start,3))
if __name__=='__main__':
    with threadpool_limits(1):main()

