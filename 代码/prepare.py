"""整理 QEvasion 与 QNLI，保留源行号并核查训练和评测数据重叠。

首次运行 python prepare.py，将下载的四个源文件保留在“缓存/原始数据”。
在代码目录离线复现可运行 python prepare.py --local-dir ../缓存/原始数据 。
两个任务分别使用官方 test 和带标签的 validation，不使用 QNLI 的无标签 test。
"""
import argparse
import hashlib
import json
import random
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import datasets
import pandas as pd
import requests
from huggingface_hub import try_to_load_from_cache

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / '结果'
SEED = 42
QN_TARGET = 10000
QE_LABELS = {'Clear Reply': 'Clear Reply', 'Clear Non-Reply': 'Clear Non-Reply',
             'Ambivalent': 'Ambivalent Reply'}
QN_LABELS = {0: 'entailment', 1: 'not_entailment'}
META = ['evasion_label', 'president', 'title', 'date', 'annotator1',
        'annotator2', 'annotator3', 'url', 'question_order']


# 直接使用固定的官方版本，不访问无标签的 QNLI 测试集。
SOURCES = {
    'qe': {
        'repo': 'ailsntua/QEvasion', 'subdir': 'data', 'config': 'default',
        'revision': '3afc18f0b582b3cfdb927822cff57ddc6e871f9c',
        'revision_utc': '2025-10-01T10:13:06Z',
        'sha256': {
            'train': 'eca7855ada118a526cc0361d745b0a55534ca35b8b604d2f9cec4257c5f9fcb3',
            'test': 'd1de67bd7b7ea68b7f49fcd1f468fd434bc2de3d84146c9217d36713c0546298',
        },
    },
    'qn': {
        'repo': 'nyu-mll/glue', 'subdir': 'qnli', 'config': 'qnli',
        'revision': 'bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c',
        'revision_utc': '2024-01-30T07:41:18Z',
        'sha256': {
            'train': 'ebc7cb70a5bbde0b0336c3d51f31bb4df4673e908e8874b090b52169b1365c6c',
            'validation': 'e69311b81dc65589286091d9905a27617a90436dd215c7a59832fa8f4f336169',
        },
    },
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_source(task, folder, offline):
    """优先按仓库名加载 QE。两种运行方式都用原始 Parquet 的 SHA-256 校验版本。"""
    src = SOURCES[task]
    repo, rev = src['repo'], src['revision']
    hub = None
    if task == 'qe' and not offline:
        try:
            hub = datasets.load_dataset('ailsntua/QEvasion', revision=rev,
                                        download_config=datasets.DownloadConfig(max_retries=1))
        except (OSError, ValueError, requests.RequestException, datasets.exceptions.DatasetNotFoundError) as err:
            print(f'Hub ({type(err).__name__}) 读取失败，改读同一版本的 Parquet。')
    files, manifest = {}, {}
    for split, expected in src['sha256'].items():
        rel = f"{src['subdir']}/{split}-00000-of-00001.parquet"
        url = f'https://huggingface.co/datasets/{repo}/resolve/{rev}/{rel}'
        path = folder / f"{repo.split('/')[-1]}_{split}.parquet"
        if not path.exists():
            if offline:
                raise FileNotFoundError(f'本地缓存缺少 {path}')
            # 复用 load_dataset 已下载的源文件，避免反复请求。
            snapshot = try_to_load_from_cache(repo, rel, revision=rev, repo_type='dataset')
            if isinstance(snapshot, str):
                content = Path(snapshot).read_bytes()
            else:
                response = requests.get(url, timeout=(15, 120))
                response.raise_for_status()
                content = response.content
            if digest(content) != expected:
                raise ValueError(f'下载内容校验失败，未写入 {path.name}')
            folder.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        if digest(path.read_bytes()) != expected:
            raise ValueError(f'{path.name} 的 SHA-256 校验失败，请核对源文件版本。')
        files[split] = str(path.resolve())
        manifest[split] = {'filename': path.name, 'url': url, 'sha256': expected}
    ds = hub if hub is not None else datasets.load_dataset('parquet', data_files=files)
    frames = {}
    for split in files:
        key = task + ('_train' if split == 'train' else '_test')
        frames[key] = ds[split].to_pandas()
        if hub is not None:
            # 同样的版本和顺序是保留原始行号及离线复现的前提。
            pd.testing.assert_frame_equal(frames[key], pd.read_parquet(files[split]))
        if task == 'qn':
            names = ds[split].features['label'].names
            assert names == list(QN_LABELS.values()), names
    info = {k: src[k] for k in ['repo', 'config', 'revision', 'revision_utc']}
    info.update(files=manifest, loader=('hub' if hub is not None else 'parquet'))
    return frames, info


def norm(x):
    """Only used to group records and audit overlaps; never a model input."""
    return ' '.join(unicodedata.normalize('NFKC', str(x)).casefold().split())


def adapt(frame, split):
    qe = split.startswith('qe')
    df = pd.DataFrame(index=frame.index)
    idx = frame['index' if qe else 'idx']
    assert idx.is_unique and (frame.index == idx).all()
    df['id'] = [f'{split}_{i:06d}' for i in idx]
    df['text_a'] = frame['question'].str.strip()
    df['text_b'] = frame['interview_answer' if qe else 'sentence'].str.strip()
    df['label'] = (frame['clarity_label'].map(QE_LABELS) if qe else
                   frame['label'].map(QN_LABELS))
    if qe:
        df['group'] = frame['url'].map(norm).str.rstrip('/')
    else:
        df['group'] = df['text_a'].map(norm)
    for col in META:
        df[col] = frame[col].fillna('') if qe else ''
    df['source_split'] = 'validation' if split == 'qn_test' else split.split('_')[1]
    df['source_row'] = idx
    for c in ['text_a','text_b','label','group']:
        assert not df[c].isna().any() and not (df[c].str.strip() == '').any()
    return df


def qn_sample(train, test):
    # Remove whole question groups if their question or any sentence occurs in validation.
    test_groups = set(test.group)
    test_candidates = set(test.text_b.map(norm))
    cross_sentence = set(train.loc[train.text_b.map(norm).isin(test_candidates),'group'])
    excluded = test_groups | cross_sentence
    groups = defaultdict(list)
    for i, g in train.group.items():
        if g not in excluded:
            groups[g].append(i)
    keys = sorted(groups)
    random.Random(SEED).shuffle(keys)
    rows = []
    for key in keys:
        if len(rows) + len(groups[key]) <= QN_TARGET:
            rows.extend(groups[key])
        if len(rows) == QN_TARGET:
            break
    selected = train.loc[sorted(rows)]
    assert len(selected) == QN_TARGET
    assert not (set(selected.group) & test_groups)
    assert not (set(selected.text_b.map(norm)) & test_candidates)
    details = {'seed': SEED, 'target_rows': QN_TARGET,
               'question_groups_shared_before': len(set(train.group) & test_groups),
               'train_groups_containing_shared_candidate': len(cross_sentence),
               'excluded_train_groups': len(set(train.group) & excluded),
               'excluded_train_rows': int(train.group.isin(excluded).sum()),
               'selected_train_groups': int(selected.group.nunique()),
               'selected_train_rows': int(len(selected))}
    return selected, details


def convert(raw):
    dfs = {k:adapt(frame,k) for k,frame in raw.items()}
    dfs['qn_train'], sample_info = qn_sample(dfs['qn_train'],dfs['qn_test'])
    OUT.mkdir(parents=True,exist_ok=True)
    for name, frame in dfs.items():
        print(name,len(frame),frame['group'].nunique(),dict(Counter(frame['label'])),flush=True)
        destination = OUT / (name + '.csv')
        encoded = frame.to_csv(index=False, lineterminator='\n').encode('utf-8')
        if not destination.exists() or destination.read_bytes() != encoded:
            destination.write_bytes(encoded)
    return dfs, sample_info


def raw_audit(frame):
    """原始字段分别计数 NULL 与非 NULL 空串，避免把测试集空标签当成一类。"""
    schema = {}
    for name, col in frame.items():
        blank = int(col.dropna().str.strip().eq('').sum()) if col.dtype == 'object' else 0
        schema[name] = dict(dtype=str(col.dtype), null=int(col.isna().sum()), blank=blank)
    target = 'clarity_label' if 'clarity_label' in frame else 'label'
    id_col = 'index' if target == 'clarity_label' else 'idx'
    return {'rows': len(frame), 'fields': schema, 'target_counts': dict(Counter(frame[target])),
            'duplicate_rows_excluding_source_id': int(frame.drop(columns=id_col).duplicated().sum())}


def audit_keys(df):
    a, b = df.text_a.map(norm), df.text_b.map(norm)
    return {'group': df.group, 'question': a, 'answer_or_sentence': b,
            'pair': pd.Series(list(zip(a, b)), index=df.index)}


def sample_audit(df, keys):
    counts = keys['pair'].value_counts()
    labels = df.label.groupby(keys['pair'], sort=False).nunique()
    words = {}
    for name in ['text_a', 'text_b']:
        lengths = df[name].map(lambda t: len(t.split()))
        words[name] = dict(min=int(lengths.min()), mean=float(lengths.mean()),
                           p50=float(lengths.median()), p95=float(lengths.quantile(.95)),
                           max=int(lengths.max()))
    result = {
        'rows': len(df), 'label_counts': dict(Counter(df.label)),
        'unique_normalized': {name: int(col.nunique()) for name, col in keys.items()},
        'duplicate_pairs_excess_trimmed': int(df.duplicated(['text_a', 'text_b']).sum()),
        'duplicate_pairs_excess_normalized': len(df) - len(counts),
        'repeated_pair_groups_normalized': int((counts > 1).sum()),
        'conflicting_pair_groups_normalized': int((labels > 1).sum()),
        'whitespace_word_counts': words,
    }
    return result


def overlap(left, right):
    result = {}
    for key, col in left.items():
        shared = set(col) & set(right[key])
        result[key] = dict(distinct=len(shared), train_rows=int(col.isin(shared).sum()),
                           test_rows=int(right[key].isin(shared).sum()))
    return result


def qe_agreement(train, test):
    # 细类归并关系只从训练集获得，测试集仅分析标注分歧，不补写真值。
    assert train.groupby('evasion_label').label.nunique().eq(1).all()
    mapping = dict(zip(train.evasion_label, train.label))
    n_same, n_agree, n_same_coarse = Counter(), Counter(), Counter()
    for row in test.itertuples():
        votes = [row.annotator1, row.annotator2, row.annotator3]
        n_same[max(Counter(votes).values())] += 1
        coarse = [mapping[v] for v in votes]
        n_agree[coarse.count(row.label)] += 1
        n_same_coarse[max(Counter(coarse).values())] += 1
    return {'train_evasion_counts': dict(Counter(train.evasion_label)),
            'train_fine_to_clarity': mapping,
            'test_fine_max_identical_votes': dict(n_same),
            'test_clarity_max_identical_votes': dict(n_same_coarse),
            'test_clarity_votes_matching_gold': dict(n_agree)}


def answer_only_stats(df):
    # 已知真值时，对每段相同回答选择频次最高的标签。仅描述样本歧义，不参与建模。
    counts = df.groupby(['text_b', 'label']).size().unstack(fill_value=0)
    ambiguous = counts.gt(0).sum(axis=1).gt(1)
    bound = int(counts.max(axis=1).sum())
    return {
        'distinct_answers': len(counts),
        'answers_with_conflicting_labels': int(ambiguous.sum()),
        'rows_with_conflicting_answers': int(counts.loc[ambiguous].sum().sum()),
        'answer_only_oracle_correct': bound,
        'answer_only_oracle_accuracy': bound / len(df),
    }


def report(raw, dfs, sources, sampling):
    keys = {k: audit_keys(df) for k, df in dfs.items()}
    info = {
        'generated_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'versions': {'datasets': datasets.__version__, 'pandas': pd.__version__},
        'sources': sources, 'sampling_qnli': sampling,
        'raw': {k: raw_audit(df) for k, df in raw.items()},
        'prepared': {k: sample_audit(df, keys[k]) for k, df in dfs.items()},
        'cross_split': {k: overlap(keys[k+'_train'], keys[k+'_test']) for k in SOURCES},
        'qe_annotation': qe_agreement(dfs['qe_train'], dfs['qe_test']),
        'qe_answer_only': {k: answer_only_stats(dfs[k]) for k in ['qe_train', 'qe_test']},
        'sha256_csv': {k: digest((OUT/(k+'.csv')).read_bytes()) for k in dfs},
        'notes': [
            'source_row 是原始分区从 0 起的 index 或 idx。qn_test 对应带标签的 validation。',
            '输入只去首尾空白，按 NFKC、casefold 和合并空白查重。QEvasion 的 URL 另去结尾斜线。',
            '问题选用子问题 question，回答选用 interview_answer。Ambivalent 统一为 Ambivalent Reply。',
            '测试集缺失标题和日期，用访谈 URL 分组。应在训练内部按 URL 划分并检查跨集同源影响。',
            '回答歧义按去首尾空白后的原文统计，上限仅限当前样本中只读回答的确定性分类器。',
            'QEvasion 保留官方全部行。对重复问答可在训练内检查标签冲突、尝试去重或按频次加权。',
            '不将受访人、来源、标注、GPT 预测及标签作为输入。测试细类为空，仅用三人标注分析分歧。',
            'QNLI 按完整问题组排除与验证问题或候选句重合的训练组，排序后按固定种子打乱整组抽取。',
        ],
    }
    path = OUT / 'data_info.json'
    path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('数据核验结果已保存至', path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    locations = parser.add_mutually_exclusive_group()
    locations.add_argument('--local-dir', type=Path, help='仅读取本地目录内四个已校验的 Parquet 源文件')
    locations.add_argument('--cache-dir', type=Path, default=BASE / '缓存' / '原始数据',
                           help='联网获取并保留原始 Parquet 的目录')
    args = parser.parse_args()
    folder = args.local_dir or args.cache_dir
    raw, sources = {}, {}
    for task in SOURCES:
        splits, sources[task] = load_source(task, folder, args.local_dir is not None)
        raw.update(splits)
    dfs, sampling = convert(raw)
    report(raw, dfs, sources, sampling)


if __name__ == '__main__':
    main()

