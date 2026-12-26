from pathlib import Path
from datasets import load_dataset
from prepare import OUT, QE_LABELS, SOURCES, adapt
import sys
import pandas as pd


def check(files):
    corpus = load_dataset("parquet", data_files=files)
    for split in ("train", "test"):
        raw = corpus[split].to_pandas()
        data = adapt(raw, "qe_" + split)
        labels = raw.clarity_label.map(QE_LABELS)
        assert labels.notna().all()
        assert labels.equals(data.label)
        print(split, len(data), "pairs")
        for name, n in labels.value_counts().items():
            print(f"  {name:20} {n:4}")

        csv = OUT / ("qe_" + split + ".csv")
        saved = pd.read_csv(csv, keep_default_na=False)
        for k in ("id", "text_a", "text_b", "label", "group"):
            assert data[k].tolist() == saved[k].tolist()


if __name__ == "__main__":
    directory = Path(sys.argv[1]) if len(sys.argv)>1 else OUT.parent / "缓存" / "原始数据"
    files = {k: str(directory / f"QEvasion_{k}.parquet") for k in ("train", "test")}
    print("QEvasion revision", SOURCES['qe']['revision'][:12])
    print("Ambivalent ->", QE_LABELS["Ambivalent"])
    check(files)
    print("Verified source rows and labels.")
