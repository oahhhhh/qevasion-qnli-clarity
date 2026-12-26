"""对齐两套预测，比较三分类、细类硬映射和概率聚合。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

OUT = Path(__file__).resolve().parents[1] / '结果'
CLASSES = ['Clear Reply', 'Ambivalent Reply', 'Clear Non-Reply']
GROUPS = {
    'Clear Reply': ['Explicit'],
    'Ambivalent Reply': ['Implicit', 'Dodging', 'General', 'Deflection', 'Partial/half-answer'],
    'Clear Non-Reply': ['Declining to answer', 'Claims ignorance', 'Clarification'],
}


def read_pairs():
    df = pd.read_csv(OUT / 'predictions.csv', keep_default_na=False, low_memory=False)
    cue = df[df.model == 'cue']
    coarse = cue[cue.task == 'qe'].set_index('id', verify_integrity=True)
    fine = cue[cue.task == 'fine'].set_index('id', verify_integrity=True)
    if set(coarse.index) != set(fine.index):
        raise ValueError('两套预测的样本编号不匹配')
    return coarse, fine.loc[coarse.index]


def main():
    coarse, fine = read_pairs()
    parent = {c: group for group, children in GROUPS.items() for c in children}
    # 映射只来自训练集的两级标签，测试集的细类多数票只用于分组核验。
    info = json.loads((OUT / 'data_info.json').read_text(encoding='utf8'))
    mapping = info['qe_annotation']['train_fine_to_clarity']
    assert parent == mapping
    scores = fine[['p_' + name for name in parent]].astype(float)
    scores.columns = list(parent)
    assert np.allclose(scores.sum(axis=1), 1) and (scores >= 0).all().all()
    mass = pd.DataFrame({c: scores[GROUPS[c]].sum(axis=1) for c in CLASSES})
    assert np.allclose(mass.sum(axis=1), 1)
    gold = coarse.gold
    preds = {'direct': coarse.prediction, 'hard': fine.prediction.map(parent),
             'sum': mass.idxmax(axis=1)}
    has_vote = fine.gold.ne('')
    match = fine.gold[has_vote].map(parent).eq(gold[has_vote])
    print(f'Paired rows: {len(gold)}   Fine majority: {has_vote.sum()}   '
          f'Parent agrees: {match.sum()}/{len(match)}')
    print('Subset      Method       N      Acc   Macro-F1   Fixed   Lost')
    reports = {}
    for subset, mask in [('all', gold.notna()), ('majority', has_vote), ('split', ~has_vote)]:
        y = gold[mask]
        base_ok = preds['direct'][mask].eq(y)
        for method, pred in preds.items():
            p = pred[mask]
            assert p.isin(CLASSES).all()
            cm = confusion_matrix(y, p, labels=CLASSES)
            rep = classification_report(y, p, labels=CLASSES, output_dict=True, zero_division=0)
            ok = p.eq(y)
            gain = int((ok & ~base_ok).sum())
            loss = int((~ok & base_ok).sum())
            reports[subset + '_' + method] = dict(matrix=cm.tolist(), report=rep,
                accuracy=float(ok.mean()), macro_f1=rep['macro avg']['f1-score'],
                fixed=gain, lost=loss)
            print(f"{subset:10}  {method:8} {len(y):5}   {ok.mean():.4f}   "
                  f"{rep['macro avg']['f1-score']:.4f}   {gain:5}  {loss:5}")
    changed = preds['hard'] != preds['sum']
    print('Hard -> sum: changed', int(changed.sum()), 'of', len(gold))
    print('Rows: actual. Columns: clear, ambivalent, non-reply.')
    for m in preds:
        print(m.ljust(8), reports['all_' + m]['matrix'])
    (OUT / 'hierarchy.json').write_text(json.dumps(reports, ensure_ascii=False, indent=2),
                                        encoding='utf8')
    rows = pd.DataFrame({'gold': gold, **preds, 'strategy': fine.prediction,
                         'has_vote': has_vote}).join(mass)
    rows.to_csv(OUT / 'hierarchy_rows.csv')


if __name__ == '__main__':
    main()
