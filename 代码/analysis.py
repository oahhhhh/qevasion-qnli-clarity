"""Group diagnostics and paired resampling of held-out interviews."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
OUT=Path(__file__).resolve().parents[1]/'结果'
metrics=json.loads((OUT/'metrics.json').read_text(encoding='utf8'))
read=lambda name:pd.read_csv(OUT/(name+'.csv'),keep_default_na=False,low_memory=False)
pred=read('predictions')
tr,te=read('qe_train'),read('qe_test')
te=te.merge(read('qe_windows'),on='id',how='left',validate='1:1')
for name in ['tf2','mini','cue','window','improved']:
    probs=pred.loc[(pred.task=='qe') & (pred.model==name)].set_index('id')
    te[name]=te.id.map(probs.prediction)
    assert te.id.map(probs.gold).equals(te.label)
labels=metrics['qe_cue']['labels']
te['word_count']=te.text_b.str.split().str.len()
te['length']=pd.cut(te.word_count,[0,100,300,np.inf],labels=['1-100','101-300','301+'])
assert tr.groupby('group').president.nunique().max()==1
te['linked']=te.group.map(tr.groupby('group').president.first()).fillna('unknown')
te['window_group']=np.where(te.chosen>0,'later',np.where(te.windows>1,'long_first','single'))
te['agreement']=[len(set(a)) for a in te[['annotator1','annotator2','annotator3']].values]
out=[]
for key in ['length','linked','window_group','agreement']:
    for g,d in te.groupby(key,observed=True):
        for m in ['tf2','mini','cue','window','improved']:
            out.append(dict(axis=key,group=g,n=len(d),model=m,correct=int((d.label==d[m]).sum()),
                counts=[int((d.label==c).sum()) for c in labels],accuracy=(d.label==d[m]).mean(),
                macro_f1=f1_score(d.label,d[m],labels=labels,average='macro',zero_division=0)))
pd.DataFrame(out).to_csv(OUT/'groups.csv',index=False)
te['ok']=te.cue==te.label
same=te.groupby(['url','question_order','text_b']).agg(n=('id','size'),labels=('label','nunique'),predictions=('cue','nunique'),right=('ok','sum'))
diff=same[same.labels>1]
diag=dict(multi_groups=int((same.n>1).sum()),multi_n=int(same.n[same.n>1].sum()),different_groups=len(diff),
          different_n=int(diff.n.sum()),same_prediction=int((diff.predictions==1).sum()),correct=int(diff.right.sum()))
for task in ['qe','qn']:
    df=read(task+'_windows')
    for k in ['train','test']:
        q=df[df.id.str.startswith(task+'_'+k+'_')]
        diag[task+'_'+k]=dict(count=len(q),over=int((q.windows>1).sum()),later=int((q.chosen>0).sum()),max_a=int(q.a_len.max()),max_q=int(q.q_len.max()))
def grouped_cm(name):
    g=pd.factorize(te.group)[0]
    y=te.label.map(labels.index).to_numpy()
    p=te[name].map(labels.index).to_numpy()
    return np.bincount(g*9+3*y+p,minlength=(g.max()+1)*9).reshape(-1,3,3)
def macro(mc):
    d=mc.sum(1)+mc.sum(2)
    return (2*mc.diagonal(axis1=1,axis2=2)/np.maximum(d,1)).mean(1)
x,y=grouped_cm('tf2'),grouped_cm('cue')
ix=np.random.default_rng(42).integers(0,len(x),size=(2000,len(x)))
delta=macro(y[ix].sum(1))-macro(x[ix].sum(1))
diag['delta_interval']=list(np.quantile(delta,[.025,.975]))
for a,b in [('tf2','cue'),('mini','cue'),('cue','improved')]:
    x,y=te[a]==te.label,te[b]==te.label
    diag[a+'_'+b]=dict(gain=int((~x&y).sum()),loss=int((x&~y).sum()))
(OUT/'diagnostics.json').write_text(json.dumps(diag,indent=2),encoding='utf8')
print(diag)
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans']
def draw(models,names,classes,name,size):
    cmap=LinearSegmentedColormap.from_list('ink',['#f4f8fb','#badbdc','#488d9b','#153957'])
    fig,axes=plt.subplots(1,len(models),figsize=size,layout='constrained')
    n=len(classes)
    for ax,m,title in zip(axes,models,names):
        cm=np.asarray(metrics[m]['matrix'])
        norm=cm/cm.sum(1)[:,None]
        ax.imshow(norm,cmap=cmap,vmin=0,vmax=1,aspect='auto')
        ax.set_xticks(range(n),classes,fontsize=8)
        ax.set_yticks(range(n),classes,fontsize=8)
        ax.set_title(title,color='#173751',weight='bold',fontsize=9.5)
        ax.tick_params(length=0,pad=3)
        for i in range(n):
            for j in range(n):
                ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=10.2,weight='bold',
                        color='white' if norm[i,j]>.55 else '#112e47')
        for s in ax.spines.values():s.set_visible(False)
        ax.set_xticks(np.arange(n+1)-.5,minor=True)
        ax.set_yticks(np.arange(n+1)-.5,minor=True)
        ax.grid(which='minor',color='white',lw=1.6)
        ax.tick_params(which='minor',length=0)
    fig.savefig(OUT/(name+'.png'),dpi=360,facecolor='white')
    plt.close(fig)
draw(['qe_tf2','qe_mini','qe_cue'],['TF-IDF 一元和二元','MiniLM 首段','首段＋问答特征'],['明确','模糊','不答'],'cm_qe',(6.12,1.80))
draw(['qn_direct','qn_cue'],['直接迁移','适配后训练'],['含答案','不含答案'],'cm_qn',(5.90,1.45))

