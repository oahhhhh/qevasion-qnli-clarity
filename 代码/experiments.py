"""Paired feature ablations, whole-question subsampling and grouped intervals."""
import train as t
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

OUT = t.OUT
SEEDS = [42, 52, 62, 72, 82]


def interval(y, baseline, alternative, groups, classes):
    """Resample groups, preserving all paired predictions within each group."""
    k = len(classes)
    ix = pd.factorize(groups)[0]
    g = ix.max() + 1
    mats = np.zeros((g, 2, k, k), dtype=int)
    nums = lambda x: pd.Categorical(x, categories=classes).codes
    for j, p in enumerate([baseline, alternative]):
        np.add.at(mats, (ix, j, nums(y), nums(p)), 1)
    rng = np.random.default_rng(42)
    differences = []
    for _ in range(100):
        a = mats[rng.integers(0, g, (20, g))].sum(axis=1)
        tp = a.diagonal(axis1=-2, axis2=-1)
        f = (2 * tp / np.maximum(a.sum(-2) + a.sum(-1), 1)).mean(-1)
        differences.extend(f[:, 1] - f[:, 0])
    return [g, *np.percentile(differences, [2.5, 97.5])]


def diagnostics(saved, d, te, raw, full):
    # Candidate coverage: retain only counts, never original questions or answers.
    held = d.iloc[te]
    cov = raw[te, 3]
    truth = held.label.to_numpy() == "entailment"
    bins = []
    for name, mask in [("zero", cov == 0), ("partial", (cov > 0) & (cov < 1)), ("complete", cov == 1)]:
        pred = full == "entailment"
        bins.append([name, int(mask.sum()), int(sum(mask & truth)), int(sum(mask & ~truth)),
                     int(sum(mask & ~truth & pred)), int(sum(mask & truth & ~pred))])
    pd.DataFrame(bins, columns="coverage n yes no fp fn".split()).to_csv(OUT / "coverage.csv", index=False)
    h = pd.read_csv(OUT / "hierarchy_rows.csv").set_index("id")
    fine = saved[(saved.task == "fine") & saved.gold.ne("")].set_index("id")
    out = []
    for strategy, subset in fine.groupby("gold"):
        part = h.loc[subset.index]
        out.append([strategy, len(part), int((subset.prediction == strategy).sum()),
                    *[int((part[c] == part.gold).sum()) for c in ["direct", "hard", "sum"]]])
    pd.DataFrame(out, columns="strategy n exact direct hard sum".split()).to_csv(
        OUT / "strategies.csv", index=False)


def chart(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    frame = rows[(rows.task == "qn") & (rows.model == "full")]
    stats = frame.groupby("pct").macro_f1.agg(["mean","std"])
    fig, ax = plt.subplots(figsize=(7.5, 2.65))
    x = np.arange(len(stats))
    for i, (_, group) in enumerate(frame.groupby("pct")):
        ax.scatter([i] * len(group), group.macro_f1, color="#9eacb7", s=18, zorder=2)
    ax.plot(x, stats["mean"], "o-", color="#005f68", lw=1.8, markersize=5, zorder=3)
    ax.set_xticks(x, [str(p) + "%" for p in stats.index])
    ax.grid(axis="y", color="#dbe3e7", linewidth=0.7)
    ax.set_ylabel("Macro-F1")
    ax.set_xlabel("Share of 10,000 training pairs")
    ax.set_ylim(.742,.782)
    ax.spines[["right","top"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "curve.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def main():
    results, checks = [], []
    saved = pd.read_csv(OUT / "predictions.csv", keep_default_na=False, low_memory=False)
    for task in ["qe", "qn"]:
        d, _, _, tr, te = t.read(task)
        feat = t.features(task, d)
        labels = t.cfg[task]
        y = d.label.to_numpy()
        w = "balanced" if task == "qe" else None
        gold, groups = y[te], d.group.iloc[te]
        raw = feat["extra"][:, :12]
        semantic = feat["mini"]
        all_cues = list(range(12))
        # Lengths, question marks, overlap, numeric/phrase cues, then cosine.
        blocks = {"full": all_cues, "no_match": [0, 1, 2, 5, 6, 7, 8, 9, 10],
                  "no_form": [0, 1, 3, 4, 11], "no_length": all_cues[2:],
                  "semantic": [], "cues_only": all_cues}

        def fit(idx, name, seed=42, budget=100):
            ss = StandardScaler().fit(raw[idx])
            def matrix(rows):
                cues = ss.transform(raw[rows]).clip(-4, 4)[:, blocks[name]] * .25
                return cues if name == "cues_only" else np.column_stack([semantic[rows], cues])
            clf = t.fit(matrix(idx), y[idx], (1, w))
            pred = np.array(labels)[t.probs(clf, matrix(te), labels).argmax(1)]
            f = f1_score(gold, pred, labels=labels, average="macro")
            results.append([task, name, budget, seed, len(idx), d.group.iloc[idx].nunique(),
                            int((y[idx] == labels[0]).sum()), (pred == gold).mean(), f])
            return pred

        def previous(model):
            df = saved[(saved.task == task) & (saved.model == model)].set_index("id").loc[d.id.iloc[te]]
            assert np.array_equal(gold, df.gold)
            return df.prediction.to_numpy()

        full = fit(tr, "full")
        assert np.array_equal(full, previous("cue")), "Full model differs from saved predictions"
        def compare(base, alt, name):
            f = lambda p: f1_score(gold, p, labels=labels, average="macro")
            checks.append([task, name, f(alt)-f(base), *interval(gold, base, alt, groups, labels),
                           int(((alt == gold) & (base != gold)).sum()),
                           int(((alt != gold) & (base == gold)).sum())])
        for name in list(blocks)[1:]:
            other = fit(tr, name)
            compare(other, full, "full-" + name)
        if task == "qe":
            h = pd.read_csv(OUT / "hierarchy_rows.csv").set_index("id").loc[d.id.iloc[te]]
            assert np.array_equal(h.direct, full)
            for rule in ["hard", "sum"]:
                compare(full, h[rule].to_numpy(), rule + "-full")
            compare(h["sum"].to_numpy(), h.hard.to_numpy(), "hard-sum")
        else:
            compare(previous("direct"), full, "full-direct")
            diagnostics(saved, d, te, raw, full)
            # Nested samples within each seed. Never split a question group.
            grouped = list(d.iloc[tr].groupby("group", sort=False).indices.values())
            for seed in SEEDS:
                order = np.random.default_rng(seed).permutation(len(grouped))
                levels = np.cumsum([len(grouped[j]) for j in order])
                for pct in [1, 5, 10, 30, 50]:
                    stop = np.abs(levels - len(tr)*pct/100).argmin() + 1
                    ids = np.sort(tr[np.concatenate([grouped[j] for j in order[:stop]])])
                    fit(ids, "full", seed, pct)

    rows = pd.DataFrame(results, columns="task model pct seed rows groups positives accuracy macro_f1".split())
    rows.to_csv(OUT / "experiments.csv", index=False)
    ci = pd.DataFrame(checks, columns="task contrast delta groups low high fixed lost".split())
    ci.to_csv(OUT / "paired.csv", index=False)
    chart(rows)
    print("Feature ablation: Macro-F1")
    print(rows[rows.pct == 100].pivot(index="model", columns="task", values="macro_f1").round(4))
    print("QNLI: complete question groups")
    print(rows[(rows.task == "qn") & (rows.model == "full")].groupby("pct").agg(
        runs=("rows","size"), n_min=("rows","min"), n_max=("rows","max"),
        avg_F1=("macro_f1","mean"), sd_F1=("macro_f1","std")).round(4).to_string(na_rep="   -"))
    print("Verified full-model predictions on both tasks.")


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
