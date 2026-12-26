"""QEvasion 的标签与文本长度分布。使用未经筛选的原始训练和测试记录。"""
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator, PercentFormatter
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "结果"
CLARITY = ("Clear Reply", "Ambivalent Reply", "Clear Non-Reply")
NAMES = ("明确回答", "模糊回答", "明确不回答")
# 细类按所属清晰度分组，组内按训练频数排列。
FINE = {
    "Explicit": ("显性", 0),
    "Dodging": ("回避", 1),
    "Implicit": ("隐性", 1),
    "General": ("一般性", 1),
    "Deflection": ("偏向性", 1),
    "Partial/half-answer": ("部分回答", 1),
    "Declining to answer": ("拒绝回答", 2),
    "Claims ignorance": ("声称无知", 2),
    "Clarification": ("澄清", 2),
}
INK = "#153453"
GRID = "#DBE4EC"
COLORS = ("#225E9B", "#008374", "#BC542C")
SIZE = (14.6 / 2.54, 6.20 / 2.54)


def read_split(split):
    with (OUT / f"qe_{split}.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    assert rows and all(r["label"] in CLARITY for r in rows)
    return rows


def lengths(rows, key):
    # 与数据统计表一致，按空白切分，不去标点或截断长文本。
    return np.array([len(r[key].split()) for r in rows])


def stats(values):
    q = np.percentile(values, (0, 25, 50, 75, 95, 100))
    return dict(n=len(values), mean=float(values.mean()), **dict(
        zip(("min", "q1", "median", "q3", "p95", "max"), q.tolist())))


def describe(rows):
    grouped = {k: [r for r in rows if r["label"] == k] for k in CLARITY}
    return {
        "n": len(rows),
        "clarity_counts": {k: len(v) for k, v in grouped.items()},
        "clarity_fraction": {k: len(v) / len(rows) for k, v in grouped.items()},
        "evasion_label_missing": sum(not r["evasion_label"].strip() for r in rows),
        "evasion_label_counts": dict(Counter(r["evasion_label"] for r in rows
                                            if r["evasion_label"].strip())),
        "lengths": {k: {"question": stats(lengths(v, "text_a")),
                        "interview_answer": stats(lengths(v, "text_b"))}
                    for k, v in {"overall": rows, **grouped}.items()},
    }


def agreement(rows):
    labels = Counter()
    support = Counter()
    for row in rows:
        votes = [row[f"annotator{i}"].strip() for i in range(1, 4)]
        counts = Counter(v for v in votes if v)
        assert set(counts) <= set(FINE)
        if counts and max(counts.values()) >= 2:
            key, n = counts.most_common(1)[0]
            labels[key] += 1
            support[n] += 1
    n = sum(labels.values())
    return {"criterion": "至少两位标注者选中同一细类，仅作共识统计",
            "majority": n, "unanimous": support[3], "two_of_three": support[2],
            "no_majority": len(rows) - n, "majority_counts": dict(labels)}


def frame(ax):
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, pad=3)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=360, facecolor="white")
    plt.close(fig)


def label_plot(data):
    fig = plt.figure(figsize=SIZE)
    a = fig.add_axes((.161, .13, .296, .625))
    b = fig.add_axes((.607, .07, .38, .79))
    fig.text(.018, .922, "（a）回答清晰度占比", fontsize=9, weight="bold")
    fig.text(.524, .922, "（b）训练集细类频数", fontsize=9, weight="bold")
    frame(a)
    frame(b)
    a.set(xlim=(0, 1.03), ylim=(2.46, -.46))
    a.set_yticks(range(3), NAMES)
    a.set_xticks([0, .25, .5, .75])
    a.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    a.grid(axis="x", lw=.5, color=GRID)
    for i, key in enumerate(CLARITY):
        for split, offset in (("train", -.165), ("test", .165)):
            h = data[split]["clarity_fraction"][key]
            color = COLORS[i]
            a.barh(i + offset, h, height=.23, edgecolor=color, lw=.9,
                   color=color if split == "train" else "white")
            a.text(h + .036, i + offset, f"{h:.1%}", va="center", fontsize=7.8)
    keys = [Patch(facecolor=INK, edgecolor=INK),
            Patch(facecolor="white", edgecolor=INK)]
    fig.legend(keys, [f"训练 {data['train']['n']:,}", f"测试 {data['test']['n']:,}"],
               loc="center", bbox_to_anchor=(.231, .825), ncol=2, fontsize=7.6,
               handlelength=1.15, handletextpad=.45, columnspacing=1.35)
    y = np.array([0, 1.26, 2.26, 3.26, 4.26, 5.26, 6.52, 7.52, 8.52])
    b.set(ylim=(9.05, -.55), xlim=(0, 1350))
    b.set_xticks([])
    b.set_yticks(y, [item[0] for item in FINE.values()])
    for row, fine in zip(y, FINE):
        value = data["train"]["evasion_label_counts"][fine]
        b.barh(row, value, height=.58, color=COLORS[FINE[fine][1]])
        b.text(value + 32, row, f"{value:,}", va="center", fontsize=7.8)
    for cut in (.63, 5.89):
        b.axhline(cut, color=GRID, lw=.55)
    save(fig, "labels")


def length_plot(rows):
    fig = plt.figure(figsize=SIZE)
    panels = [fig.add_axes((x0, .16, .365, .615)) for x0 in (.101, .604)]
    fields = (("text_a", [1, 2, 5, 10, 20, 40, 80], "目标子问题"),
              ("text_b", [1, 5, 20, 100, 500, 2000], "完整回答"))
    for ax, (key, ticks, label) in zip(panels, fields):
        frame(ax)
        for i, target in enumerate(CLARITY):
            values = lengths([row for row in rows if row["label"] == target], key)
            x, freq = np.unique(values, return_counts=True)
            assert x[0] >= 1
            # 每条曲线分别除以本类总记录数。延伸到共同横轴右端。
            lo, hi = .93, max(ticks[-1], lengths(rows, key).max()) * 1.09
            ax.step([lo, *x, hi], [0, *(freq.cumsum() / len(values)), 1],
                    label=NAMES[i], where="post", lw=1.3, color=COLORS[i])
        ax.set_xscale("log")
        ax.set(xlim=(lo, hi), ylim=(-.015, 1.025))
        ax.set_xticks(ticks, [str(v) for v in ticks])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_yticks([0, .25, .5, .75, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="both", lw=.5, color=GRID)
        ax.set_title(label + "词数", fontsize=8.7, weight="bold", pad=5)
    fig.legend(*panels[0].get_legend_handles_labels(), loc="center",
               bbox_to_anchor=(.5, .945), ncol=3, handlelength=1.7, columnspacing=2.0)
    fig.text(.5, .018, f"全体 {len(rows):,} 对问答　　横轴为词数（对数刻度）　　纵轴为类内累计占比",
             ha="center", fontsize=7.35)
    save(fig, "lengths")


def main():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"],
        "axes.unicode_minus": False, "legend.frameon": False, "font.size": 7.8,
        "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "xtick.color": INK, "ytick.color": INK,
    })
    train, test = read_split("train"), read_split("test")
    assert (len(train), len(test)) == (3448, 308), "请使用完整 QEvasion 训练集和测试集"
    assert all(CLARITY[FINE[r["evasion_label"]][1]] == r["label"] for r in train)
    all_rows = train + test
    data = {
        "unit": "每条目标子问题与原始完整回答计为一对，按空白分词",
        "train": describe(train), "test": describe(test), "all": describe(all_rows),
        "test_fine_agreement": agreement(test),
    }
    label_plot(data)
    length_plot(all_rows)
    (OUT / "eda.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")
    for split in ("train", "test", "all"):
        print(split, data[split]["n"], data[split]["clarity_counts"])
    print(data["test_fine_agreement"])


if __name__ == "__main__":
    main()

