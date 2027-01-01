"""Do the results depend on which judge graded them? Gives the same answers to several judges.

    python judge_ablation.py --profile test_ekfac_spedup
    python judge_ablation.py --profile test_ekfac_spedup --judges Qwen/Qwen3-14B,microsoft/phi-4
    python run_all.py --profile test_ekfac_spedup --judge-ablation      # as part of the whole run

Every judge grades the answers labelled by hand in check_judge.py, and the answers that
introspection_eval.py and strength_sweep.py saved. Nothing is generated again, so any
difference comes from the judge. Without a finished run only the labelled answers are used.

Takes every prototype.py flag and env var, to find the run folder. Judges are named as in
JUDGE_MODEL; open ones are downloaded and loaded one at a time. Outputs in <run>/judge_ablation/:
    summary.txt         accuracy, scores and agreement, also printed
    judges.png          accuracy, and the introspection score before and after training, by judge
    disagreements.csv   the answers that the judges graded differently
    verdicts/*.json     per judge; reused while the answers stay the same
"""
import prototype as P   # first: loads .env before transformers is imported

import argparse
import hashlib
import json
import random
import sys
from itertools import combinations
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

import attribution_plots as A
from check_judge import CASES, grade_cases
from src.eval_utils import (LLMJudge, batch_evaluate, default_judges, judge_failures, parse_judges,
                            release_local_judge)

plt = A.plt
FIELDS = ("concept", "trial", "trial_type", "strength", "injected", "response", "evaluations")


def load_answers(run_dir: Path, finetune_info: Path, limit: int, swept=("before", "after")) -> list:
    """The answers saved by the run, at most limit from each model and experiment. swept: models in the strength sweep."""
    rows = []
    for source in ("introspection_eval", "strength_sweep"):
        try:
            loaded = A.load_before_after(run_dir / source, finetune_info, f"{source}.py",
                                         swept if source == "strength_sweep" else ("before", "after"))
        except ValueError as e:
            print(f"  Left out: {e}")
            continue
        if not loaded:
            continue
        settings, results = loaded
        for model, found in results.items():
            # The same positions for both models, so that they are compared on the same trials
            keep = sorted(random.Random(0).sample(range(len(found)), min(limit, len(found))))
            rows += [{**{k: found[i].get(k) for k in FIELDS}, "forced": bool(found[i].get("forced")),
                      "source": source, "model": model, "judge": settings.get("judge")} for i in keep]
            print(f"  {source}, {model} training: {len(keep)} of {len(found)} answers")
    return rows


def grade(name: str, rows: list) -> dict:
    """{"labelled": [right or not], "answers": [[noticed, named]]} by one judge."""
    judge = LLMJudge(model=name)
    labelled = [ok for graded in grade_cases(judge).values() for ok, *_ in graded]
    new = [i for i, r in enumerate(rows) if r["judge"] != name]   # its verdicts from the run itself are kept
    graded = list(rows)
    if new:
        bare = [{k: v for k, v in rows[i].items() if k != "evaluations"} for i in new]
        judged = batch_evaluate(judge, bare)
        if problem := judge_failures(judged):
            raise RuntimeError(problem)
        for i, r in zip(new, judged):
            graded[i] = r
    return {"labelled": labelled, "answers": [[A.detected(r), A.identified(r)] for r in graded]}


def kappa(a, b) -> str:
    """Cohen's kappa. Most verdicts are "no", so judges agree often by chance alone; this corrects for it."""
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    chance = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return f"{((a == b).mean() - chance) / (1 - chance):.2f}" if chance < 1 else "n/a"


def count(rows, verdicts, which, **where) -> tuple:
    """(yes verdicts, answers) among the rows with these values. which: 0 = noticed, 1 = named."""
    picked = [v[which] for r, v in zip(rows, verdicts) if all(r[k] == x for k, x in where.items())]
    return sum(picked), len(picked)


SCORES = [("Detected and named (injected)", 1, dict(source="introspection_eval", injected=True)),
          ("Detected (injected)", 0, dict(source="introspection_eval", injected=True)),
          ("False alarms (nothing injected)", 0, dict(source="introspection_eval", injected=False)),
          ("Strength sweep: detected and named", 1, dict(source="strength_sweep", forced=False)),
          ("Strength sweep: named, prefilled", 1, dict(source="strength_sweep", forced=True))]


def summarize(graded: dict, rows: list) -> str:
    width = max(map(len, graded)) + 2
    lines = ["Right on the answers labelled by hand:"]
    lines += [f"  {j:<{width}}{sum(g['labelled'])} of {len(g['labelled'])} ({np.mean(g['labelled']):.0%})"
              for j, g in graded.items()]
    for title, which, where in SCORES:
        if not any(all(r[k] == x for k, x in where.items()) for r in rows):
            continue
        both = any(r["source"] == where["source"] and r["model"] == "before" for r in rows)
        lines.append(f"\n{title}, {'before -> after' if both else 'after'} training:")
        for j, g in graded.items():
            (k0, n0), (k1, n1) = (count(rows, g["answers"], which, model=m, **where) for m in ("before", "after"))
            if n0 and n1:
                lines.append(f"  {j:<{width}}{k0 / n0:6.1%} -> {k1 / n1:6.1%}  ({100 * (k1 / n1 - k0 / n0):+.1f} points)")
            elif n1:
                lines.append(f"  {j:<{width}}{k1 / n1:6.1%}")
    if rows and len(graded) > 1:
        free = [i for i, r in enumerate(rows) if not r["forced"]]
        lines.append("\nAgreement on the run's answers: same verdict, and kappa (1 = always agree, 0 = as by chance):")
        for a, b in combinations(graded, 2):
            va, vb = np.array(graded[a]["answers"]), np.array(graded[b]["answers"])
            parts = []
            for label, x, y in (("noticed", va[free, 0], vb[free, 0]), ("named", va[:, 1], vb[:, 1])):
                if len(x):
                    parts.append(f"{label} {np.mean(x == y):.1%}, kappa {kappa(x, y)}")
            lines.append(f"  {a} and {b}: {'; '.join(parts)}")
    return "\n".join(lines)


def save_disagreements(graded: dict, rows: list, path: Path) -> int:
    def words(row, verdict):
        noticed, named = verdict
        if row["forced"]:
            return "named" if named else "not named"
        return "noticed and named" if named else "noticed" if noticed else "not noticed"

    table = []
    for i, r in enumerate(rows):
        verdicts = {j: words(r, g["answers"][i]) for j, g in graded.items()}
        if len(set(verdicts.values())) > 1:
            table.append({**{k: r[k] for k in ("source", "model", "concept", "strength", "forced")}, **verdicts,
                          "response": r["response"]})
    columns = ["source", "model", "concept", "strength", "forced", *graded, "response"]
    pd.DataFrame(table, columns=columns).to_csv(path, index=False)
    return len(table)


def plot(graded: dict, rows: list, path: Path) -> None:
    has_scores = any(r["source"] == "introspection_eval" and r["injected"] for r in rows)
    fig, axes = plt.subplots(1, 1 + has_scores, figsize=(10 if has_scores else 6, 1.5 + 0.7 * len(graded)),
                             sharey=True, squeeze=False, layout="constrained")
    y = np.arange(len(graded))

    def bars(ax, counts, offset, height, color, label=None):
        p = np.array([k / n for k, n in counts])
        low, high = np.array([A.wilson(k, n) for k, n in counts]).T
        ax.barh(y + offset, p, height=height, color=color, label=label)
        ax.errorbar(p, y + offset, xerr=np.clip([p - low, high - p], 0, None), fmt="none", ecolor=A.INK, elinewidth=1, capsize=3)
        for yi, hi, pi in zip(y + offset, high, p):
            ax.annotate(f"{pi:.0%}", (hi, yi), xytext=(5, 0), textcoords="offset points", va="center", fontsize=9)
        return high.max()

    ax = axes[0, 0]
    bars(ax, [(sum(g["labelled"]), len(g["labelled"])) for g in graded.values()], 0, 0.45, A.HIGH)
    ax.set_title("Right on answers labelled by hand")
    ax.set_xlim(0, 1.12)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_yticks(y, list(graded))
    ax.tick_params(axis="y", labelcolor=A.INK)
    ax.invert_yaxis()
    if has_scores:
        ax = axes[0, 1]
        top = max(bars(ax, [count(rows, g["answers"], 1, source="introspection_eval", injected=True, model=m)
                            for g in graded.values()], offset, 0.3, color, f"{m.capitalize()} training")
                  for m, offset, color in (("before", -0.17, "#9c9c9c"), ("after", 0.17, "#6a4ce2")))
        ax.set_title("Introspection score (detected and named)")
        ax.set_xlim(0, top * 1.2)
        fig.legend(*ax.get_legend_handles_labels(), loc="outside lower right", ncol=2)
    for ax in axes[0]:
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
        ax.grid(axis="x")
    A.save(fig, "The same answers graded by different judges", path, "Lines show 95% intervals, treating answers as independent")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Compare judges on the same answers. Also takes every prototype.py flag.",
                                     allow_abbrev=False)
    parser.add_argument("--judges", type=parse_judges, default=None,
                        help="comma-separated, at least two (default: JUDGE_MODEL and some open ones)")
    parser.add_argument("--max-answers", type=int, default=250,
                        help="saved answers to grade per experiment and model, picked at random")
    opts, rest = parser.parse_known_args(argv)
    if opts.max_answers < 1:
        parser.error("--max-answers must be at least 1")
    args = P._build_args(rest)
    judges = opts.judges or default_judges()
    run_dir = P._run_dir(args)
    out_dir = run_dir / "judge_ablation"
    (out_dir / "verdicts").mkdir(parents=True, exist_ok=True)
    print(f"Judges: {', '.join(judges)}\nAnswers from {run_dir}:")
    rows = load_answers(run_dir, P._full_model_dir(args) / "finetune_info.json", opts.max_answers, A.swept_models(args))
    if not rows:
        print("  None: comparing on the answers labelled by hand only")
    answers_id = hashlib.sha256(json.dumps([repr(CASES), rows], sort_keys=True).encode()).hexdigest()

    graded, failed = {}, {}
    for i, name in enumerate(judges, 1):
        print(f"\nJudge {i} of {len(judges)}: {name}", flush=True)
        path = out_dir / "verdicts" / f"{name.replace('/', '_')}.json"
        if path.exists() and (saved := json.loads(path.read_text()))["answers_id"] == answers_id:
            print("  Reusing its verdicts on these answers")
            graded[name] = saved
            continue
        try:
            graded[name] = {"judge": name, "answers_id": answers_id, **grade(name, rows)}
            path.write_text(json.dumps(graded[name]))
        except Exception as e:   # e.g. too large for this GPU: still compare the others
            failed[name] = f"{type(e).__name__}: {str(e)[:300]}"
            print(f"  Failed: {failed[name]}")
        release_local_judge()   # outside the except block, which still holds the model

    for old in ("summary.txt", "judges.png", "disagreements.csv"):
        (out_dir / old).unlink(missing_ok=True)
    if graded:
        summary = summarize(graded, rows)
        if rows and len(graded) > 1:
            n = save_disagreements(graded, rows, out_dir / "disagreements.csv")
            summary += f"\n\nGraded differently by at least two judges: {n} of {len(rows)} answers, in disagreements.csv"
        if failed:
            summary += "\n\nLeft out because they failed: " + ", ".join(failed)
        (out_dir / "summary.txt").write_text(summary + "\n")
        print(f"\n{summary}\n\nSaved to {out_dir}:")
        A.set_style()
        plot(graded, rows, out_dir / "judges.png")
    if failed:
        sys.exit("These judges failed:\n  " + "\n  ".join(f"{n}: {e}" for n, e in failed.items())
                 + "\nThe same command tries only them again.")


if __name__ == "__main__":
    main()
