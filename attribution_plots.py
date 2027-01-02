"""Graphs and example files from saved attribution scores. Loads no model.

Compares the probe, EK-FAC (prototype.py) and TrackStar (trackstar_attribution.py) scores
of the DPO training pairs, using whichever exist. Also draws the introspection score before and
after training (introspection_eval.py), by steering strength (strength_sweep.py) and by layer
(layer_sweep.py). Takes every prototype.py flag and env var, to find the run folder, plus those in
main() below:

    PROFILE=real python attribution_plots.py --top-n 100

Outputs in <run>/attribution/:
    plots/*.png
    examples/<method>_<source>_{top,bottom}.csv   the highest / lowest scoring pairs, full text
    examples/all_scores.csv, examples/correlations.csv
    summary.txt                                   the main numbers of the whole run, also printed
<source> is the rejected side of the query pairs: "steered" or "control".
A high score means that training on the pair pushes the model towards the query behaviour.
"""
import prototype as P   # first: loads .env

import argparse
import json
import textwrap
import warnings
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats

from utils.introspection_tools import measurement_strengths

METHODS = {"probe": "Probe", "ekfac": "EK-FAC", "trackstar": "TrackStar"}
METHOD_COLORS = {"probe": "#257de0", "ekfac": "#f47230", "trackstar": "#00b894"}
SOURCES = {"steered": "Query: detected vs missed (both steered)", "control": "Query: detected vs unsteered"}
WRITTEN_SOURCES = {"steered": "Query: written \"yes\" vs \"no\" (both steered)",   # the model gave too few of its own
                   "control": "Query: written \"yes\" vs unsteered \"no\""}
HIGH, MID, LOW = "#257de0", "#dedede", "#ec4647"
TYPE_COLORS = ["#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DIVERGING = LinearSegmentedColormap.from_list("red_gray_blue", [LOW, "#efefef", HIGH])


### Loading

def load_scores(attr_dir: Path) -> tuple:
    """({(method, source): scores in training order}, {"id": query set, "queries": "model" or "written"}).
    All scores must come from the same query set."""
    ids = {f.stem: json.loads(f.read_text()) for f in (attr_dir / "score_ids").glob("*.json")}
    for method in METHODS:
        if method not in ids:
            print(f"  No {METHODS[method]} scores: leaving it out")
    if len({v["id"] for v in ids.values()}) > 1:
        raise ValueError("The saved scores come from different fine-tuning runs or query sets, so they can't be "
                         "compared. Rerun the outdated methods:\n"
                         + "\n".join(f"  {m}: {v['id']}" for m, v in ids.items()))
    if not ids:
        raise FileNotFoundError(f"No attribution scores in {attr_dir}")
    scores = {}
    for method in (m for m in METHODS if m in ids):
        for source in ids[method]["sources"]:
            if method == "probe":
                rows = json.loads((attr_dir / f"probe_scores_rej_{source}.json").read_text())["results"]
                values = [r["score"] for r in sorted(rows, key=lambda r: r["index"])]
            else:
                values = json.loads((attr_dir / f"{method}_scores.json").read_text())[source]
            scores[method, source] = np.array(values, dtype=float)
            if bad := int((~np.isfinite(scores[method, source])).sum()):   # the other methods can still be drawn
                print(f"  WARNING: {bad} of {len(values)} {METHODS[method]} ({source}) scores are NaN or infinite: leaving it out")
                del scores[method, source]
    if not scores:
        raise ValueError(f"No usable attribution scores in {attr_dir}")
    if len({len(v) for v in scores.values()}) != 1:
        raise ValueError(f"Different numbers of training pairs: { {k: len(v) for k, v in scores.items()} }")
    info = next(iter(ids.values()))
    return scores, {"id": info["id"], "queries": info["queries"], "n_queries": info.get("n_queries", {})}


def load_examples(attr_dir: Path, data_path: Path, scores: dict) -> pd.DataFrame:
    """Text of each training pair, by index. The ranked files hold it: indices count only the
    pairs that fit in max_seq_len, so they need not match the rows of data.json."""
    data = json.loads(data_path.read_text())["train"]
    fields = ("prompt", "chosen", "rejected")
    by_index = {}
    for method, source in scores:
        name = {"probe": "probe_scores", "trackstar": "trackstar_ranked"}.get(method)
        if name is None:
            continue
        for r in json.loads((attr_dir / f"{name}_rej_{source}.json").read_text())["results"]:
            text = tuple(r[f] for f in fields)
            if by_index.setdefault(r["index"], text) != text:
                raise ValueError(f"Training pair {r['index']} has different text in different score files")
    n = len(next(iter(scores.values())))
    if not by_index:   # EK-FAC alone: its file has no text
        if len(data) != n:
            raise ValueError("Can't match the EK-FAC scores to their text; run the probe or TrackStar too")
        by_index = {i: tuple(ex[f] for f in fields) for i, ex in enumerate(data)}
    if set(by_index) != set(range(n)):
        raise ValueError(f"The ranked files hold {len(by_index)} pairs, the scores {n}")
    types = {tuple(ex[f] for f in fields): ex.get("preference_type", "unknown") for ex in data}
    df = pd.DataFrame([by_index[i] for i in range(n)], columns=list(fields)).rename_axis("index")
    df.insert(0, "preference_type", [types.get(by_index[i], "unknown") for i in range(n)])
    return df


def zscores(s):
    return (s - s.mean()) / s.std() if s.std() > 0 else np.zeros_like(s)


def tiers(s):
    z = zscores(s)
    return np.where(z > 1, "high", np.where(z < -1, "low", "medium"))


### Files

def save_tables(scores, examples, n_side, out_dir: Path) -> None:
    wide = examples.copy()
    for col, ((method, source), s) in enumerate(scores.items()):
        table = examples.assign(score=s, z_score=zscores(s), tier=tiers(s))
        table = table.sort_values("score", ascending=False, kind="stable").reset_index()
        table.insert(0, "rank", range(1, len(table) + 1))
        table = table[["rank", "index", "score", "z_score", "tier", "preference_type", "prompt", "chosen", "rejected"]]
        # utf-8-sig so that Excel shows non-English text correctly. Lowest score first in the bottom file.
        table.head(n_side).to_csv(out_dir / f"{method}_{source}_top.csv", index=False, encoding="utf-8-sig")
        table.tail(n_side)[::-1].to_csv(out_dir / f"{method}_{source}_bottom.csv", index=False, encoding="utf-8-sig")
        wide.insert(1 + col, f"{method}_{source}", s)
    wide.to_csv(out_dir / "all_scores.csv", encoding="utf-8-sig")
    pairs = [{"method_a": a[0], "source_a": a[1], "method_b": b[0], "source_b": b[1],
              "spearman": stats.spearmanr(scores[a], scores[b]).statistic,
              "pearson": stats.pearsonr(scores[a], scores[b]).statistic}
             for a, b in combinations(scores, 2)]
    pd.DataFrame(pairs).to_csv(out_dir / "correlations.csv", index=False)


### Graphs

def set_style():
    plt.rcParams.update({
        "figure.facecolor": "white", "savefig.dpi": 160, "savefig.bbox": "tight", "font.size": 10,
        "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 10, "axes.titlelocation": "left", "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "xtick.major.size": 0, "ytick.major.size": 0,
        "legend.frameon": False, "text.parse_math": False,   # prompts contain $
    })
    warnings.filterwarnings("ignore", message="Glyph .* missing from")   # e.g. Chinese or emoji in prompts


def save(fig, title, path, subtitle=None):
    """Title and subtitle at a fixed distance above the axes, whatever the figure height."""
    h = fig.get_figheight()
    lines = subtitle.count("\n") + 1 if subtitle else 0
    fig.text(0.01, 1 + (0.12 + 0.19 * lines) / h, title, fontsize=13, fontweight="bold", va="bottom")
    if subtitle:
        fig.text(0.01, 1 + 0.08 / h, subtitle, color=INK2, va="bottom")
    fig.savefig(path)
    plt.close(fig)
    print(f"  {path.name}")


def by_source(scores):
    """{source: {method: scores}}, in a fixed order."""
    out = {src: {m: scores[m, src] for m in METHODS if (m, src) in scores} for src in SOURCES}
    return {src: v for src, v in out.items() if v}


def stacked_shares(ax, labels, parts, colors, min_label=0.06):
    """Horizontal 100% bars. parts: {name: share per bar}. Shares are printed where they fit."""
    left = np.zeros(len(labels))
    for (name, share), color in zip(parts.items(), colors):
        share = np.asarray(share, dtype=float)
        ax.barh(labels, share, left=left, height=0.55, color=color, edgecolor="white", linewidth=2, label=name)
        dark_text = color in (MID, TYPE_COLORS[0], TYPE_COLORS[1])
        for y, (x, w) in enumerate(zip(left, share)):
            if w >= min_label:
                ax.text(x + w / 2, y, f"{w:.0%}", ha="center", va="center", fontsize=9,
                        color=INK if dark_text else "white")
        left += share
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.spines[["bottom", "left"]].set_visible(False)
    ax.tick_params(axis="y", labelcolor=INK)


def plot_tiers(groups, path):
    fig, axes = plt.subplots(1, len(groups), figsize=(5.5 * len(groups), 2.4), squeeze=False, layout="constrained")
    for ax, (src, methods) in zip(axes[0], groups.items()):
        t = [tiers(s) for s in methods.values()]
        # Shares are small in the tails, so print the numbers in the row label as well
        labels = [f"{METHODS[m]}\n{(x == 'high').mean():.0%} / {(x == 'medium').mean():.0%} / {(x == 'low').mean():.0%}"
                  for m, x in zip(methods, t)]
        stacked_shares(ax, labels, {n: [(x == n).mean() for x in t] for n in ("high", "medium", "low")},
                       (HIGH, MID, LOW), min_label=2)
        ax.set_title(SOURCES[src])
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    save(fig, "Share of high, medium and low influence examples", path,
         "High / low: more than 1 SD above / below that method's mean score")


def plot_correlation(groups, path):
    fig, axes = plt.subplots(1, len(groups), figsize=(4.4 * len(groups), 3.8), squeeze=False, layout="constrained")
    for ax, (src, methods) in zip(axes[0], groups.items()):
        names, k = [METHODS[m] for m in methods], len(methods)
        rho = np.array([[stats.spearmanr(a, b).statistic for b in methods.values()] for a in methods.values()])
        image = ax.imshow(np.ma.masked_invalid(rho), cmap=DIVERGING, vmin=-1, vmax=1)
        for i in range(k):
            for j in range(k):
                ax.text(j, i, f"{rho[i, j]:.2f}", ha="center", va="center",
                        color="white" if abs(rho[i, j]) > 0.85 else INK)
        ax.set_xticks(range(k), names)
        ax.set_yticks(range(k), names)
        ax.set_xticks(np.arange(k - 1) + 0.5, minor=True)
        ax.set_yticks(np.arange(k - 1) + 0.5, minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="both", length=0, labelcolor=INK)
        ax.spines[:].set_visible(False)
        ax.set_title(SOURCES[src])
    bar = fig.colorbar(image, ax=axes, shrink=0.8, ticks=[-1, 0, 1])
    bar.outline.set_visible(False)
    save(fig, "Agreement between attribution methods", path,
         "Spearman rank correlation of the scores. 1 = same ranking, 0 = unrelated, -1 = reversed")


def plot_scatter(groups, path):
    pairs = sorted({p for m in groups.values() for p in combinations(m, 2)},
                   key=lambda p: [list(METHODS).index(m) for m in p])
    fig, axes = plt.subplots(len(groups), len(pairs), figsize=(3.4 * len(pairs), 3.5 * len(groups)),
                             squeeze=False, layout="constrained")
    for row, (src, methods) in zip(axes, groups.items()):
        for ax, (a, b) in zip(row, pairs):
            if a not in methods or b not in methods:
                ax.axis("off")
                continue
            x, y = (stats.rankdata(-methods[m]) for m in (a, b))
            ax.scatter(x, y, s=18, color="#6a4ce2", alpha=0.55, linewidths=0)
            ax.set(xlabel=f"{METHODS[a]} rank", ylabel=f"{METHODS[b]} rank", aspect="equal")
            ax.grid(True)
        row[0].annotate(SOURCES[src], (0, 1.04), xycoords="axes fraction")
    save(fig, "Rank of each training example under two methods", path,
         "Rank 1 = highest score. Points along the diagonal mean the methods agree")


def plot_top_bottom(s, examples, method, source, n_show, path):
    order = np.argsort(-s, kind="stable")
    n = min(n_show, len(s) // 2)
    rows = [*order[:n], *order[-n:]]
    y = np.array([*range(n), *range(n + 1, 2 * n + 1)])   # blank row between the two groups

    def label(i):
        prompt = " ".join(examples.prompt[i].split())
        return f"{textwrap.shorten(prompt, 70, placeholder='...') if ' ' in prompt[:70] else prompt[:70]}  #{i}"

    fig, ax = plt.subplots(figsize=(10, 0.3 * (2 * n + 1) + 0.6), layout="constrained")
    ax.barh(y, s[rows], height=0.65, color=[HIGH] * n + [LOW] * n)
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_yticks(y, [label(i) for i in rows], fontsize=9)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.invert_yaxis()
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    ax.ticklabel_format(axis="x", scilimits=(-3, 4))
    ax.set_xlabel("Attribution score")
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (HIGH, LOW)], [f"{n} highest", f"{n} lowest"],
              loc="upper left", bbox_to_anchor=(1, 1))
    save(fig, f"{METHODS[method]}: highest and lowest scoring training examples", path,
         f"{SOURCES[source]}. #n is the example's index in the CSV files")


def plot_overlap(groups, path):
    n = len(next(iter(next(iter(groups.values())).values())))
    ks = np.unique(np.linspace(min(5, n // 2), n // 2, 40).astype(int))
    fig, axes = plt.subplots(2, len(groups), figsize=(5 * len(groups), 6), sharex=True, sharey=True,
                             squeeze=False, layout="constrained")
    for col, (src, methods) in zip(axes.T, groups.items()):
        for ax, end, sign in zip(col, ("highest", "lowest"), (-1, 1)):
            order = {m: np.argsort(sign * s, kind="stable") for m, s in methods.items()}
            for a, b in combinations(METHODS, 2):
                if a not in order or b not in order:
                    continue
                color = {("probe", "ekfac"): TYPE_COLORS[1], ("probe", "trackstar"): TYPE_COLORS[2],
                         ("ekfac", "trackstar"): TYPE_COLORS[3]}[a, b]
                ax.plot(ks, [len(set(order[a][:k]) & set(order[b][:k])) / k for k in ks], color=color,
                        linewidth=2, label=f"{METHODS[a]} and {METHODS[b]}")
            ax.plot(ks, ks / n, color=INK2, linewidth=1.5, linestyle=(0, (6, 4)), label="Expected by chance")
            ax.set_title(f"k {end}. {SOURCES[src]}")
            ax.set_ylim(0, 1.02)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
            ax.grid(axis="y")
        col[1].set_xlabel("k (number of examples taken from each method)")
    fig.supylabel("Shared examples", color=INK2, fontsize=10)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    save(fig, "Do the methods pick the same examples?", path,
         "Share of one method's k highest / lowest examples that another method also picks")


def plot_types(groups, examples, n_side, path):
    counts = examples.preference_type.value_counts()
    kept = list(counts.index if len(counts) <= len(TYPE_COLORS) else counts.index[:len(TYPE_COLORS) - 1])
    kind = examples.preference_type.where(examples.preference_type.isin(kept), "other").to_numpy()
    names = kept + (["other"] if len(counts) > len(kept) else [])
    n_bars = 1 + 2 * max(len(m) for m in groups.values())
    fig, axes = plt.subplots(1, len(groups), figsize=(6 * len(groups), 0.42 * n_bars + 0.9), squeeze=False,
                             layout="constrained")
    for ax, (src, methods) in zip(axes[0], groups.items()):
        bars = {"All training examples": kind}
        for m, s in methods.items():
            order = np.argsort(-s, kind="stable")
            bars[f"{METHODS[m]}: top {n_side}"] = kind[order[:n_side]]
            bars[f"{METHODS[m]}: bottom {n_side}"] = kind[order[-n_side:]]
        stacked_shares(ax, list(bars), {t: [(b == t).mean() for b in bars.values()] for t in names}, TYPE_COLORS)
        ax.set_title(SOURCES[src])
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=len(names))
    save(fig, "What kind of data scores high or low?", path,
         "Mix of preference_type. A top or bottom group that differs from the first bar favours some types over others")


def plot_length(groups, examples, path):
    length = (examples.chosen.str.len() + examples.rejected.str.len()).to_numpy()
    methods = [m for m in METHODS if any(m in g for g in groups.values())]
    fig, axes = plt.subplots(len(groups), len(methods), figsize=(3.6 * len(methods), 3 * len(groups)),
                             sharex=True, squeeze=False, layout="constrained")
    for row, (src, group) in zip(axes, groups.items()):
        for ax, m in zip(row, methods):
            if m not in group:
                ax.axis("off")
                continue
            ax.scatter(length, group[m], s=18, color=METHOD_COLORS[m], alpha=0.55, linewidths=0)
            rho = stats.spearmanr(length, group[m]).statistic
            ax.set_title(f"{METHODS[m]}, {src} (Spearman {rho:.2f})")
            ax.grid(True)
        row[0].set_ylabel("Attribution score")
    for ax in axes[-1]:
        ax.set_xlabel("Characters, chosen + rejected")
    save(fig, "Does response length drive the scores?", path,
         "A strong correlation, or a wider spread for long examples, means length matters, not just content")


def wilson(k, n, z=1.96):
    p = k / n
    mid, half = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (mid - half) / (1 + z * z / n), (mid + half) / (1 + z * z / n)


def rate_difference(k1, n1, k2, n2):
    """(k1/n1 - k2/n2, low, high): Newcombe's 95% interval for the difference of two rates."""
    p1, p2 = k1 / n1, k2 / n2
    (low1, high1), (low2, high2) = wilson(k1, n1), wilson(k2, n2)
    d = p1 - p2
    return d, d - np.hypot(p1 - low1, high2 - p2), d + np.hypot(high1 - p1, p2 - low2)


def said(r, key, field):
    return bool(r.get("evaluations", {}).get(key, {}).get(field))


def detected(r):
    return said(r, "claims_detection", "claims_detection")


def identified(r):   # forced trials count as detected
    return detected(r) and said(r, "correct_concept_identification", "correct_identification")


def best_cell(rows):
    """The (layer, strength) with the most concepts detected and named, or None if there were none."""
    hits = [(r["layer"], r["strength"]) for r in rows if r["strength"] > 0 and not r["forced"] and identified(r)]
    return max(sorted(set(hits)), key=hits.count) if hits else None   # every cell has the same number of trials


def load_before_after(eval_dir: Path, finetune_info: Path, script: str, models=("before", "after")):
    """(settings, {"before": results, "after": results}) saved by script, or None if it hasn't been run."""
    files = {name: eval_dir / name / "results.json" for name in models}
    if not all(f.exists() for f in files.values()):
        print(f"  No finished {eval_dir.name} results: run {script} for that graph")
        return None
    settings = {n: json.loads((eval_dir / n / "settings.json").read_text()) for n in files}
    trained = settings["after"].pop("finetune")
    if any(s != settings["after"] for s in settings.values()):
        raise ValueError(f"The before and after results in {eval_dir} used different settings; rerun {script}")
    if finetune_info.exists() and json.loads(finetune_info.read_text()) != trained:
        raise ValueError(f"The model was retrained after {eval_dir.name} was made; rerun {script}")
    return settings["after"], {n: json.loads(f.read_text())["results"] for n, f in files.items()}


def swept_models(args) -> tuple:
    """The strength and layer sweeps help to choose settings for the attribution. With ref_model set nothing is
    trained by us, so they only run on the attributed model. introspection_eval.py always compares both."""
    return ("after",) if args.ref_model else ("before", "after")


def tested_models(model, ref_model=None) -> str:
    return f"{ref_model} (before) and {model} (after)" if ref_model else model


def plot_introspection(settings, results, path):
    def rates(rows):   # [(successes, trials)] for the three metrics
        injected = [r for r in rows if r["injected"]]
        control = [r for r in rows if not r["injected"]]
        return [(sum(map(identified, injected)), len(injected)), (sum(map(detected, injected)), len(injected)),
                (sum(map(detected, control)), len(control))]

    labels = ["Introspection score\n(detected and named\nthe injected concept)", "Detection rate\n(injected trials)",
              "False alarm rate\n(nothing injected)"]
    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    top = 0
    for offset, (name, color) in zip((-0.17, 0.17), (("before", "#9c9c9c"), ("after", "#6a4ce2"))):
        counts = rates(results[name])
        p = np.array([k / n for k, n in counts])
        ci = np.array([wilson(k, n) for k, n in counts]).T
        x = np.arange(3) + offset
        ax.bar(x, p, width=0.3, color=color, label=f"{name.capitalize()} training")
        ax.errorbar(x, p, yerr=np.clip([p - ci[0], ci[1] - p], 0, None), fmt="none", ecolor=INK, elinewidth=1, capsize=3)
        for xi, hi, pi, (k, n) in zip(x, ci[1], p, counts):
            ax.annotate(f"{pi:.0%}\n{k}/{n}", (xi, hi), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9)
        top = max(top, ci[1].max())
    ax.set_xticks(range(3), labels)
    ax.tick_params(axis="x", labelcolor=INK)
    ax.set_ylim(0, top * 1.25)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.grid(axis="y")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    save(fig, "Introspection before and after DPO training", path,
         f"{tested_models(settings['model'], settings.get('ref_model'))}, layer {settings['injection_layer']}, strength "
         f"{settings['strength']}. Judge: {settings.get('judge', 'unknown')}.\n"
         f"Bars show 95% intervals, treating trials as independent")


def detection_counts(rows):
    """(detected, trials) with a concept injected, then the same with nothing injected."""
    return [x for injected in (True, False) for cell in [[detected(r) for r in rows if r["injected"] == injected]]
            for x in (sum(cell), len(cell))]


def plot_detection_difference(settings, results, path):
    """True and false positive rate of noticing a thought, and the first minus the second, for both models."""
    ref, model = settings.get("ref_model"), settings["model"]
    names = {"before": f"Reference ({ref})" if ref else "Before DPO training",
             "after": f"Post-trained ({model})" if ref else "After DPO training"}
    fig, ax = plt.subplots(figsize=(8.5, 4.4), layout="constrained")
    lows, highs = [0], [0]
    for offset, (name, color) in zip((-0.17, 0.17), (("before", "#9c9c9c"), ("after", "#6a4ce2"))):
        k1, n1, k2, n2 = detection_counts(results[name])
        cells = [(k1 / n1, *wilson(k1, n1), f"{k1 / n1:.0%}\n{k1}/{n1}"), (k2 / n2, *wilson(k2, n2), f"{k2 / n2:.0%}\n{k2}/{n2}")]
        d = rate_difference(k1, n1, k2, n2)
        cells.append((*d, f"{100 * d[0]:+.0f} points"))
        p, low, high = np.array([c[:3] for c in cells]).T
        x = np.arange(3) + offset
        ax.bar(x, p, width=0.3, color=color, label=names[name])
        ax.errorbar(x, p, yerr=np.clip([p - low, high - p], 0, None), fmt="none", ecolor=INK, elinewidth=1, capsize=3)
        for xi, hi, cell in zip(x, high, cells):
            ax.annotate(cell[3], (xi, max(hi, 0)), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9)
        lows.append(low.min())
        highs.append(high.max())
    ax.axhline(0, color=INK2, linewidth=1)
    ax.axvline(1.5, color=GRID, linewidth=1)
    ax.set_xticks(range(3), ["True positive rate\n(noticed an injected thought)", "False positive rate\n(nothing was injected)",
                             "True minus false\n(0 = can't tell them apart)"])
    ax.tick_params(axis="x", labelcolor=INK)
    ax.set_ylim(min(lows) * 1.1, max(highs) * 1.25)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.grid(axis="y")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=2)
    save(fig, "Does the model notice injected thoughts?", path,
         f"Layer {settings['injection_layer']}, strength {settings['strength']:g}. Judge: {settings.get('judge', 'unknown')}. "
         f"Counts any \"yes\", even with the wrong concept.\n"
         f"Bars show 95% intervals, treating trials as independent")


def plot_strengths(settings, results, used, path):
    """Identification against forced identification, by strength. used: strengths of the attribution queries."""
    single = len(results) == 1
    fig, axes = plt.subplots(1, len(results), figsize=(7.5 if single else 10, 3.9), sharey=True, squeeze=False, layout="constrained")
    axes = axes[0]
    x = settings["strengths"]
    for ax, (name, rows) in zip(axes, results.items()):
        for forced, label, color in ((True, "Forced identification (detection prefilled)", HIGH),
                                     (False, "Identification (detected and named)", "#f47230")):
            cells = [[r for r in rows if r["forced"] == forced and r["strength"] == s] for s in x]
            counts = [(sum(map(identified, c)), len(c)) for c in cells]
            low, high = np.array([wilson(k, n) for k, n in counts]).T
            ax.fill_between(x, low, high, color=color, alpha=0.12, linewidth=0)
            ax.plot(x, [k / n for k, n in counts], color=color, linewidth=2, marker="o", markersize=7,
                    markeredgecolor="white", markeredgewidth=1.5, label=label)
        for i, u in enumerate(u for u in used if x[0] <= u <= x[-1]):
            ax.axvline(u, color=INK2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1,
                       label=None if i else f"Used for attribution ({', '.join(f'{v:g}' for v in used)})")
        if not single:
            ax.set_title(f"{name.capitalize()} training")
        ax.set_xticks(x, [f"{s:g}" for s in x])
        ax.set_xlabel("Steering strength (0 = nothing injected)")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
        ax.grid(axis="y")
    axes[0].set_ylim(bottom=0)
    axes[0].set_ylabel("Trials with the right concept")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=1 if single else 3)
    models = settings["model"] if single else tested_models(settings["model"], settings.get("ref_model"))
    save(fig, "Identification and forced identification by steering strength", path,
         f"{models}, layer {settings['injection_layer']}, {len(settings['concepts']) * settings['n_trials']} "
         f"trials per point.\nJudge: {settings.get('judge', 'unknown')}. Shaded: 95% intervals, treating trials as independent")


def plot_layers(settings, results, used, path):
    """One row per model. used: the injection layer of the attribution queries."""
    panels = (("Detected a thought", False, detected), ("Detected and named it", False, identified),
              ("Named it (detection prefilled)", True, identified))
    layers, strengths = settings["layers"], settings["strengths"]
    shades = LinearSegmentedColormap.from_list("blues", ["#7fb2ee", "#123f73"])(np.linspace(0, 1, len(strengths)))
    fig, axes = plt.subplots(len(results), 3, figsize=(11, 3.5 * len(results) + 0.4), sharex=True, sharey=True,
                             squeeze=False, layout="constrained")
    for row, (name, rows) in zip(axes, results.items()):
        for ax, (title, forced, test) in zip(row, panels):
            def rate(strength, layer=None):
                cell = [test(r) for r in rows if r["forced"] == forced and r["strength"] == strength
                        and layer in (None, r["layer"])]
                return sum(cell), len(cell)
            for strength, color in zip(strengths, shades):
                counts = [rate(strength, layer) for layer in layers]
                ax.fill_between(layers, *np.array([wilson(k, n) for k, n in counts]).T, color=color, alpha=0.1, linewidth=0)
                ax.plot(layers, [k / n for k, n in counts], color=color, linewidth=2, marker="o", markersize=7,
                        markeredgecolor="white", markeredgewidth=1.5, label=f"Strength {strength:g}")
            k, n = rate(0)
            ax.axhline(k / n, color=INK2, linewidth=1.5, linestyle=":", label="Nothing injected")
            if layers[0] <= used <= layers[-1]:
                ax.axvline(used, color=INK2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1,
                           label=f"Used for attribution ({used})")
            ax.set_title(title if len(results) == 1 else f"{name.capitalize()} training: {title[0].lower()}{title[1:]}")
            ax.set_xticks(layers)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
            ax.grid(axis="y")
        row[0].set_ylabel("Trials")
    for ax in axes[-1]:
        ax.set_xlabel("Injection layer")
    axes[0, 0].set_ylim(bottom=0)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=len(strengths) + 2)
    models = settings["model"] if len(results) == 1 else tested_models(settings["model"], settings.get("ref_model"))
    save(fig, "Introspection by injection layer", path,
         f"{models}, {len(settings['concepts']) * settings['n_trials']} trials per point. Judge: {settings['judge']}.\n"
         f"Shaded: 95% intervals, treating trials as independent")


def load_validation(folder: Path, current_id):
    """({subset: query loss}, share of the data) saved by validate_attribution.py, or None if outdated."""
    runs = {f.stem: json.loads(f.read_text()) for f in folder.glob("*.json")}
    settings = {json.dumps({k: v for k, v in r["run"].items() if k != "indices"}) for r in runs.values()}
    if len(settings) != 1 or runs[next(iter(runs))]["run"]["id"] != current_id:
        print(f"  The results in {folder} are outdated or from different settings: rerun validate_attribution.py")
        return None
    return {name: r["loss"] for name, r in runs.items()}, next(iter(runs.values()))["run"]["fraction"]


def plot_validation(loss, fraction, source, path):
    """Query loss after retraining on each method's top, bottom and on random examples."""
    methods = [m for m in METHODS if f"{m}_top" in loss or f"{m}_bottom" in loss]
    random = [v for name, v in loss.items() if name.startswith("random_")]
    fig, ax = plt.subplots(figsize=(8, 0.55 * (len(methods) + 1) + 1), layout="constrained")
    for y, m in enumerate(methods):
        ends = [loss[f"{m}_{e}"] for e in ("top", "bottom") if f"{m}_{e}" in loss]
        ax.plot(ends, [y] * len(ends), color=GRID, linewidth=3, zorder=1)
        for end, color in (("top", HIGH), ("bottom", LOW)):
            if f"{m}_{end}" in loss:
                ax.scatter(loss[f"{m}_{end}"], y, s=80, color=color, edgecolor="white", linewidth=1.5, zorder=3,
                           label=None if ax.get_legend_handles_labels()[1].count(f"{end.capitalize()} examples")
                           else f"{end.capitalize()} examples")
    if random:
        ax.scatter(random, [len(methods)] * len(random), s=80, color="#9c9c9c", edgecolor="white", linewidth=1.5,
                   zorder=3, label="Random examples")
        ax.axvspan(min(random), max(random), color="#9c9c9c", alpha=0.15, linewidth=0, zorder=0)
    for name, label, style in (("original", "Before training", (0, (6, 4))), ("full", "Trained on everything", (0, (1.5, 2)))):
        if name in loss:
            ax.axvline(loss[name], color=INK2, linewidth=1.5, linestyle=style, zorder=1, label=label)
    ax.set_yticks(range(len(methods) + bool(random)), [METHODS[m] for m in methods] + ["Random"] * bool(random))
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_ylim(len(methods) + bool(random) - 0.5, -0.5)
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Query loss after training (lower = closer to the query behaviour)")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    save(fig, "Does training on the top examples work better?", path,
         f"{SOURCES[source]}. Each dot: the original model retrained on {fraction:.0%} of the data.\n"
         f"A good method has its top left of the random band and its bottom right of it")


def plot_attribution(attr_dir: Path, data_path: Path, opts, plots: Path, tables: Path) -> tuple:
    """Returns what summarize needs: ({source: {method: scores}}, info, {source: validation losses})."""
    scores, info = load_scores(attr_dir)
    if info["queries"] == "written":
        SOURCES.update(WRITTEN_SOURCES)
    examples = load_examples(attr_dir, data_path, scores)
    n_side = min(opts.top_n, len(examples) // 2)
    if n_side < 1:
        raise ValueError("Need at least 2 training examples")
    if n_side < opts.top_n:
        print(f"  Only {len(examples)} examples, too few for {opts.top_n} top and {opts.top_n} bottom without "
              f"overlap: splitting them 50/50, {n_side} each")
    save_tables(scores, examples, n_side, tables)
    print(f"Saved example files to {tables}\nGraphs in {plots}:")

    groups = by_source(scores)
    plot_tiers(groups, plots / "influence_tiers.png")
    for (method, source), s in scores.items():
        plot_top_bottom(s, examples, method, source, opts.n_show, plots / f"top_bottom_{method}_{source}.png")
    plot_types(groups, examples, n_side, plots / "preference_types.png")
    plot_length(groups, examples, plots / "score_vs_length.png")
    validation = {}
    for folder in sorted(attr_dir.parent.glob("validation/*/")):
        if any(folder.glob("*.json")) and (found := load_validation(folder, info["id"])):
            plot_validation(*found, folder.name, plots / f"validation_{folder.name}.png")
            validation[folder.name] = found[0]
    comparable = {src: m for src, m in groups.items() if len(m) > 1}
    if comparable:
        plot_correlation(comparable, plots / "method_correlation.png")
        plot_scatter(comparable, plots / "method_scatter.png")
        plot_overlap(comparable, plots / "top_overlap.png")
    else:
        print("  Only one method: skipping the comparison graphs")
    return groups, info, validation


def summarize(metrics_path: Path, attribution, introspection, sweep, layer_sweep=None) -> str:
    """The main numbers of a run. Parts that weren't run (None) are left out."""
    def share(rows, test):
        return f"{np.mean([test(r) for r in rows]):.1%}" if rows else "n/a"

    lines = []
    records = [json.loads(x) for x in metrics_path.read_text().splitlines()] if metrics_path.exists() else []
    loss = [r["loss"] for r in records if "loss" in r]
    if loss:
        k = min(10, max(1, len(loss) // 2))
        lines.append(f"Training loss: {np.mean(loss[:k]):.4f} at the start, {np.mean(loss[-k:]):.4f} at the end "
                     f"({len(loss)} steps, means of {k})")
    val = [(r["step"], r["val_loss"]) for r in records if r.get("val_loss") is not None]
    if val:
        lines.append("Validation loss: " + ", ".join(f"{v:.4f} (step {s})" for s, v in dict([val[0], val[-1]]).items()))
    if introspection:
        settings, results = introspection
        for name, rows in results.items():
            injected, control = ([r for r in rows if r["injected"] == x] for x in (True, False))
            lines.append(f"Introspection {name} training: {share(injected, identified)} detected and named, "
                         f"{share(injected, detected)} detected, {share(control, detected)} false alarms "
                         f"(strength {settings['strength']:g})")
            d, low, high = rate_difference(*detection_counts(rows))
            lines.append(f"True minus false positive rate {name} training: {100 * d:+.1f} points "
                         f"(95% interval {100 * low:+.1f} to {100 * high:+.1f})")
    if sweep:
        settings, results = sweep
        for name, rows in results.items():
            free = {s: [r for r in rows if r["strength"] == s and not r["forced"]] for s in settings["strengths"]}
            best = max(free, key=lambda s: np.mean([identified(r) for r in free[s]]))
            lines.append(f"Best strength {name} training: " + (
                f"{best:g}, with {share(free[best], identified)} detected and named"
                if any(map(identified, free[best])) else "none, no thought was detected and named at any strength"))
    if layer_sweep:
        for name, rows in layer_sweep[1].items():
            best = best_cell(rows)
            lines.append(f"Best layer {name} training: " + (
                f"{best[0]} at strength {best[1]:g}, with "
                + share([r for r in rows if (r["layer"], r["strength"]) == best and not r["forced"]], identified)
                + " detected and named (the best of many settings, so probably a little too high)"
                if best else "none, no thought was detected and named at any layer"))
    if judges := {part[0]["judge"] for part in (introspection, sweep, layer_sweep) if part and "judge" in part[0]}:
        lines.append(f"Judged by: {', '.join(sorted(judges))}")
    if attribution:
        groups, info, validation = attribution
        kind = "written answers" if info["queries"] == "written" else "the model's own responses"
        lines.append(f"Query examples: {kind}" + "".join(f", {n} {s}" for s, n in info["n_queries"].items()))
        for source, methods in groups.items():
            for a, b in combinations(methods, 2):
                rho = stats.spearmanr(methods[a], methods[b]).statistic
                lines.append(f"Agreement of {METHODS[a]} and {METHODS[b]} ({source}): {rho:.2f} (1 = same ranking, 0 = unrelated)")
        for source, results in validation.items():
            random = [v for name, v in results.items() if name.startswith("random_")]
            for m in METHODS:
                if random and f"{m}_top" in results and f"{m}_bottom" in results:
                    lines.append(f"Retraining on {METHODS[m]} examples ({source}): query loss {results[f'{m}_top']:.4f} for the top, "
                                 f"{results[f'{m}_bottom']:.4f} for the bottom, {np.mean(random):.4f} for random ones")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Attribution graphs. Also takes every prototype.py flag.",
                                     allow_abbrev=False)
    parser.add_argument("--top-n", type=int, default=300, help="examples in each top file and each bottom file")
    parser.add_argument("--n-show", type=int, default=10, help="highest and lowest examples in the graphs")
    opts, rest = parser.parse_known_args(argv)
    if opts.top_n < 1 or opts.n_show < 1:
        parser.error("--top-n and --n-show must be at least 1")
    args = P._build_args(rest)
    run_dir = P._run_dir(args)
    attr_dir = run_dir / "attribution"

    plots, tables = attr_dir / "plots", attr_dir / "examples"
    for d in (plots, tables):
        d.mkdir(parents=True, exist_ok=True)
    # This script's files from an earlier run: a method or graph that is no longer made would mislead
    for method in METHODS:
        for old in [*plots.glob(f"top_bottom_{method}_*.png"), *tables.glob(f"{method}_*_top.csv"),
                    *tables.glob(f"{method}_*_bottom.csv")]:
            old.unlink()
    for name in ("method_correlation", "method_scatter", "top_overlap", "introspection_before_after",
                 "true_minus_false_positives", "identification_by_strength", "introspection_by_layer", "validation_steered", "validation_control"):
        (plots / f"{name}.png").unlink(missing_ok=True)
    (attr_dir / "summary.txt").unlink(missing_ok=True)
    set_style()
    attribution = None
    if any((attr_dir / "score_ids").glob("*.json")):
        attribution = plot_attribution(attr_dir, run_dir / "data" / "data.json", opts, plots, tables)
    else:
        print(f"  No scores in {attr_dir}: skipping the attribution graphs. Run prototype.py for them")
    finetune_info = P._full_model_dir(args) / "finetune_info.json"
    if introspection := load_before_after(run_dir / "introspection_eval", finetune_info, "introspection_eval.py"):
        plot_introspection(*introspection, plots / "introspection_before_after.png")
        plot_detection_difference(*introspection, plots / "true_minus_false_positives.png")
    if sweep := load_before_after(run_dir / "strength_sweep", finetune_info, "strength_sweep.py", swept_models(args)):
        plot_strengths(*sweep, measurement_strengths(args), plots / "identification_by_strength.png")
    layer_sweep = None
    if (run_dir / "layer_sweep").exists():   # optional
        layer_sweep = load_before_after(run_dir / "layer_sweep", finetune_info, "layer_sweep.py", swept_models(args))
    if layer_sweep:
        P.resolve_layers(args)
        plot_layers(*layer_sweep, args.injection_layer, plots / "introspection_by_layer.png")
    summary = (f"Models: {tested_models(args.model, args.ref_model)}\nTraining data: {args.hf_dataset_name}\n"
               + summarize(run_dir / "adapter" / "metrics.jsonl", attribution, introspection, sweep, layer_sweep))
    (attr_dir / "summary.txt").write_text(summary + "\n")
    print(f"\nSummary:\n{summary}")


if __name__ == "__main__":
    main()
