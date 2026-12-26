"""Fetch the pinned public Sentence Transformer model, or reuse a local copy."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os, hashlib, requests
REPO='sentence-transformers/all-MiniLM-L6-v2'
REV='1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
SHA='53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db'
ROOT=Path(os.environ.get('NLP_MODEL_DIR',Path(__file__).resolve().parents[1]/'缓存'/'all-MiniLM-L6-v2'))
FILES='modules.json config.json config_sentence_transformers.json special_tokens_map.json tokenizer.json tokenizer_config.json vocab.txt sentence_bert_config.json 1_Pooling/config.json model.safetensors'.split()

def fetch(name):
    path=ROOT/name
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.is_file() and (name!='model.safetensors' or hashlib.sha256(path.read_bytes()).hexdigest()==SHA):
        return
    err=''
    for server in ['https://huggingface.co','https://hf-mirror.com']:
        try:
            r=requests.get(f'{server}/{REPO}/resolve/{REV}/{name}',timeout=(15,100))
            r.raise_for_status()
            data=r.content
            if name=='model.safetensors' and hashlib.sha256(data).hexdigest()!=SHA:
                raise ValueError('Unexpected model hash')
            if name.endswith('.json'):r.json()
            path.write_bytes(data)
            print('Downloaded',name,len(data),flush=True)
            return
        except Exception as e:err=str(e)
    raise RuntimeError(name+' '+err[:250])

def ensure_model():
    with ThreadPoolExecutor(4) as pool:list(pool.map(fetch,FILES))
    return ROOT

if __name__=='__main__':print(ensure_model())

