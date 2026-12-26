"""Recompute held-out scores and check probability columns from the submitted predictions."""
import csv,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

out=Path(__file__).resolve().parents[1]/'结果'
M=json.loads((out/'metrics.json').read_text(encoding='utf8'))
B=defaultdict(list)
with (out/'predictions.csv').open(encoding='utf-8-sig') as inp:
    for r in csv.DictReader(inp):B[r['task']+'_'+r['model']].append(r)
print('Task  Method                N     Acc  Macro-F1')
for key,x in M.items():
    rows=B[key]
    labels=x['labels']
    scores=np.array([[float(r['p_'+c]) for c in labels] for r in rows])
    assert np.allclose(scores.sum(1),1)
    assert np.allclose(scores.clip(0,1),scores)
    assert len({r['id'] for r in rows})==len(rows)
    assert np.array_equal(np.array(labels)[scores.argmax(1)],[r['prediction'] for r in rows])
    good=[r for r in rows if r['gold']]
    y,t=zip(*[(r['gold'],r['prediction']) for r in good])
    assert confusion_matrix(y,t,labels=labels).tolist()==x['matrix']
    acc=accuracy_score(y,t)
    f=f1_score(y,t,labels=labels,average='macro',zero_division=0)
    assert abs(acc-x['accuracy'])<1e-12 and abs(f-x['macro_f1'])<1e-12
    method={'tf1':'TF-IDF uni','tf2':'TF-IDF uni+bi','mini':'MiniLM',
            'majority':'Majority','window':'Best window','cue':'MiniLM + cues',
            'improved':'Window + cues','direct':'Direct transfer'}[x['model']]
    print(f"{x['task'].upper():5} {method:18} {len(y):4}  {acc:.4f}    {f:.4f}")
print('All probabilities and matrices verified.')

