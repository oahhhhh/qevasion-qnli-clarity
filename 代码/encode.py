"""Frozen all-MiniLM-L6-v2. One row per original pair, including shared long answers."""
from pathlib import Path
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['TOKENIZERS_PARALLELISM']='false'
import random, json, time, hashlib, sys
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from model_files import ensure_model, REV

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'结果'
CFG=json.loads((ROOT/'代码'/'config.json').read_text(encoding='utf8'))
SEED=CFG['seed']
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.use_deterministic_algorithms(True)
torch.set_num_threads(4)

def pairs(task):
    return pd.concat([pd.read_csv(OUT/f'{task}_{s}.csv',keep_default_na=False) for s in ['train','test']],ignore_index=True)

@torch.inference_mode()
def embed(model,chunks):
    order=sorted(range(len(chunks)),key=lambda k:len(chunks[k]))
    block=CFG['batch']
    out=np.zeros((len(order),384),np.float32)
    for i in range(0,len(order),block):
        indices=order[i:i+block]
        items=[{'input_ids':model.tokenizer.build_inputs_with_special_tokens(chunks[j])} for j in indices]
        inputs=model.tokenizer.pad(items,padding=True,return_tensors='pt',verbose=False).to(model.device)
        enc=model(dict(inputs))['sentence_embedding']
        out[indices]=torch.nn.functional.normalize(enc,p=2,dim=1).cpu().numpy()
    return out

def run(model,task):
    start=time.perf_counter()
    df=pairs(task)
    texts=list(dict.fromkeys([*df.text_a,*df.text_b]))
    tok=model.tokenizer(texts,add_special_tokens=False,truncation=False,verbose=False)['input_ids']
    chunks=[]
    spans={}
    width=CFG['wordpieces']
    for t,ids in zip(texts,tok):
        beg=len(chunks)
        for i in range(0,max(1,len(ids)),CFG['stride']):
            chunks.append(ids[i:i+width])
            if i+width>=len(ids):break
        spans[t]=(beg,len(chunks),len(ids))
    print(task,'texts',len(texts),'windows',len(chunks),flush=True)
    M=embed(model,chunks)
    Q=[];A=[];B=[];meta=[]
    for row in df.itertuples():
        j,_,qlen=spans[row.text_a]
        i,k,alen=spans[row.text_b]
        q=M[j]
        scores=(M[i:k]*q).sum(axis=1)
        pick=int(scores.argmax())
        Q.append(q); A.append(M[i]); B.append(M[i+pick])
        meta.append([row.id,qlen,alen,k-i,pick,float(scores[0]),float(scores[pick])])
    cache=ROOT/'缓存'
    cache.mkdir(exist_ok=True)
    np.savez(cache/f'{task}.npz',q=Q,first=A,best=B,ids=np.asarray(df.id,dtype='U'))
    pd.DataFrame(meta,columns=['id','q_len','a_len','windows','chosen','first_cos','best_cos']).to_csv(OUT/f'{task}_windows.csv',index=False)
    elapsed=time.perf_counter()-start
    print(task,'pair count',len(df),'encoding seconds',round(elapsed,3),flush=True)
    return {'seconds':elapsed,'distinct_texts':len(texts),'windows':len(chunks)}

if __name__=='__main__':
    model=SentenceTransformer(str(ensure_model()),local_files_only=True,device='cuda' if torch.cuda.is_available() else 'cpu')
    assert model.max_seq_length==CFG['wordpieces']+2
    info={'torch':torch.__version__,'device':torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
          'model_revision':REV,'python':sys.version.split()[0]}
    print(info,flush=True)
    for t in ('qe','qn'):info[t]=run(model,t)
    (OUT/'encoding.json').write_text(json.dumps(info,indent=2),encoding='utf8')

