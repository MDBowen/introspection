"""Optional check of the attribution methods: does training on their top examples work better?

For each method, retrains the original model on the top and on the bottom share of its
ranking, and on random subsets of the same size, then measures the query loss that the
attribution was computed for. If a method is right, its top examples lower that loss more
than random ones do, and its bottom examples less.

Not part of the normal run. Needs finished attribution scores:

    PROFILE=olmo1b python validate_attribution.py --fraction 0.25
    python run_all.py --profile olmo1b --validate          # as part of everything

--shard 1/4 does a quarter of the runs, for use on several GPUs at once. Outputs go to
<run>/validation/<source>/<subset>.json; attribution_plots.py draws them.
"""
import prototype as P   # first: loads .env before transformers is imported

import argparse
import functools
import json
import shutil
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from attribution_plots import load_scores
from introspection_eval import load_original_model
from utils.kronfluence_utils import AttributionTask

N_RANDOM = 3


def subsets(scores: dict, source: str, fraction: float, seed: int) -> dict:
    """{name: indices of training pairs}, all of the same size and in training order."""
    chosen = {m: s for (m, src), s in scores.items() if src == source}
    if not chosen:
        raise ValueError(f"No attribution scores for the {source!r} queries")
    n = len(next(iter(chosen.values())))
    k = max(1, int(fraction * n))
    out = {}
    for method, s in chosen.items():
        order = np.argsort(-s, kind="stable")
        out[f"{method}_top"], out[f"{method}_bottom"] = order[:k], order[-k:]
    for i in range(N_RANDOM):
        out[f"random_{i}"] = np.random.default_rng([seed, i]).choice(n, k, replace=False)
    return {name: sorted(int(i) for i in idx) for name, idx in out.items()}


def query_loss(args, wrapper, dataset, tokenizer) -> float:
    """Mean of the attribution's measurement (AttributionTask.compute_measurement) over the query pairs."""
    model = wrapper.model.eval()
    task = AttributionTask(args, wrapper)
    device = next(model.parameters()).device
    collate = functools.partial(P.attribution_collate_fn, tokenizer=tokenizer, ref_logprobs=None)
    total = 0.0
    with torch.no_grad():
        for batch in DataLoader(dataset, batch_size=args.ekfac_batch_size, collate_fn=collate):
            total += task.compute_measurement({k: v.to(device) for k, v in batch.items()}, model).item()
    return total / len(dataset)


def train_on(args, examples, work_dir):
    """The original model after the same DPO training as in finetune, on these examples only."""
    torch.manual_seed(args.seed)
    wrapper = load_original_model(args)
    if wrapper.tokenizer.pad_token is None:
        wrapper.tokenizer.pad_token = wrapper.tokenizer.eos_token
    P._detect_model_is_instruct(wrapper.tokenizer)
    wrapper.model = P.add_lora(wrapper.model, args)
    work_dir.mkdir(parents=True, exist_ok=True)
    train_args = SimpleNamespace(**{**vars(args), "save_every": -1, "eval_every": -1})
    P._train_dpo(wrapper, wrapper.model, wrapper.tokenizer, examples, [], work_dir, train_args, None)
    wrapper.model = wrapper.model.merge_and_unload()
    return wrapper


def main(argv=None):
    parser = argparse.ArgumentParser(description="Retrain on top, bottom and random examples. Also takes every "
                                                 "prototype.py flag.", allow_abbrev=False)
    parser.add_argument("--fraction", type=float, default=0.25, help="share of the training pairs in each subset")
    parser.add_argument("--source", default="steered", choices=["steered", "control"], help="which query set")
    parser.add_argument("--shard", default="1/1", help="i/n: do the i-th of n parts")
    opts, rest = parser.parse_known_args(argv)
    if not 0 < opts.fraction <= 0.5:
        parser.error("--fraction must be above 0 and at most 0.5, or top and bottom overlap")
    shard, n_shards = (int(x) for x in opts.shard.split("/"))
    if not 1 <= shard <= n_shards:
        parser.error("--shard must be i/n with 1 <= i <= n")
    args = P._build_args(rest)

    # The trained model, for its query pairs and their reference log-probs: every run is
    # measured against the same references, or the losses would not be comparable.
    inputs = P.load_attribution_inputs(args)
    if opts.source not in inputs.measurement_datapoints:
        raise ValueError(f"No {opts.source!r} query pairs in this run")
    queries = P.build_query_datasets(args, inputs)[opts.source]
    tokenizer = inputs.tokenizer
    scores, info = load_scores(inputs.out_dir)
    if info["id"] != inputs.query_set_id:
        raise ValueError("The attribution scores are for another model or query set: rerun the attribution")
    out_dir = P._run_dir(args) / "validation" / opts.source
    out_dir.mkdir(parents=True, exist_ok=True)
    train_examples = inputs.train_examples
    inputs.wrapper.cleanup()   # one model in memory at a time
    settings = {"id": inputs.query_set_id, "fraction": opts.fraction, "seed": args.seed}
    plan = {"original": None, "full": None, **subsets(scores, opts.source, opts.fraction, args.seed)}

    for name, indices in list(plan.items())[shard - 1::n_shards]:
        path = out_dir / f"{name}.json"
        run = {**settings, "indices": indices}
        if path.exists() and json.loads(path.read_text())["run"] == run:
            print(f"{name}: already done")
            continue
        print(f"\n{name}: " + ("no training" if indices is None else f"training on {len(indices)} pairs"))
        work_dir = out_dir / f"work_{name}"
        if name == "full":
            wrapper = P.load_finetuned_model(args)
        elif name == "original":
            wrapper = load_original_model(args)
        else:
            wrapper = train_on(args, [train_examples[i] for i in indices], work_dir)
        loss = query_loss(args, wrapper, queries, tokenizer)
        wrapper.cleanup()
        del wrapper
        path.write_text(json.dumps({"run": run, "loss": loss}))
        shutil.rmtree(work_dir, ignore_errors=True)   # this run's adapter; only the loss is needed
        print(f"{name}: query loss {loss:.4f}")


if __name__ == "__main__":
    main()
