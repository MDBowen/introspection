"""TrackStar attribution with the DPO loss, through bergson.

Scores the same training pairs against the same steered measurement pairs, with the
same two losses, as the EK-FAC attribution in prototype.py (run_ekfac).

bergson's own `trackstar` pipeline computes one loss per row. The DPO loss covers two
rows (chosen and rejected), and TrackStar normalizes each example's gradient, so row
scores can't be added up afterwards as pair_scores does for kronfluence. Here the two
rows' gradients are summed as they are collected, and bergson's projection, Hessian and
preconditioning then work on one gradient per pair.

Needs a finished train stage. Takes every prototype.py flag and env var, plus those in
main() below:

    PROFILE=real python trackstar_attribution.py --projection-dim 16

Outputs go to <run>/attribution/:
    trackstar_scores.json                 {source: [one score per training pair]}, as ekfac_scores.json
    trackstar_ranked_rej_<source>.json    pairs sorted by score, with their text
A positive score means that training on the pair lowers the measurement loss, as for EK-FAC.
"""
import prototype as P   # first: loads .env before transformers is imported

import argparse
import functools
import json
from dataclasses import dataclass, replace
from typing import Callable, Dict, List

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from bergson import GradientProcessor
from bergson.collector.collector import HookCollectorBase
from bergson.config import InversionConfig
from bergson.hessians.preconditioner import DensePreconditioner
from bergson.process_autocorrelation import process_autocorrelation_matrices
from bergson.process_grads import normalize_and_aggregate_grads
from bergson.utils.math import compute_lambda

from utils.kronfluence_utils import AttributionTask

Grads = Dict[str, torch.Tensor]   # module name -> [n_pairs, gradient dim]


@dataclass(kw_only=True)
class PairGradientCollector(HookCollectorBase):
    """Collects one projected gradient per chosen/rejected pair.

    Expects batches of 2B rows, all chosen then all rejected, as the collate functions in
    prototype.py build them. After backward(), mod_grads holds [B, dim] per module.
    """

    def setup(self) -> None:
        pass

    def teardown(self) -> None:
        pass

    def process_batch(self, indices: list[int], **kwargs) -> None:
        pass

    # Project in float32 even if the model runs in bfloat16
    def forward_hook(self, module, a) -> None:
        super().forward_hook(module, a.float())

    def backward_hook(self, module, g) -> None:
        rows = self._compute_gradient(module, g.float())   # [2B, dim]
        chosen, rejected = rows.chunk(2)
        self.mod_grads[module._name] = (chosen + rejected).cpu()


def collect_pair_gradients(model, dataset, loss_fn: Callable, collate_fn: Callable, modules: List[str],
                           processor: GradientProcessor, batch_size: int, desc: str) -> Grads:
    """Gradient of loss_fn(batch, model) for every pair in dataset, in dataset order.

    loss_fn must return a sum over pairs, so that each pair's gradient is its own.
    """
    collector = PairGradientCollector(model=model, target_modules=set(modules), processor=processor)
    device = next(model.parameters()).device
    collected = {name: [] for name in collector.target_info}
    for batch in tqdm(DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn), desc=desc):
        batch = {k: v.to(device) for k, v in batch.items()}
        with collector:
            loss_fn(batch, model).backward()
        for name, chunks in collected.items():
            chunks.append(collector.mod_grads[name])
        collector.mod_grads.clear()
    return {name: torch.cat(chunks) for name, chunks in collected.items()}


def check_finite(grads: Grads, label: str) -> None:
    bad = sorted({i for g in grads.values() for i in (~g.isfinite().all(dim=1)).nonzero()[:, 0].tolist()})
    if bad:
        raise RuntimeError(f"{len(bad)} {label} gradients are NaN or infinite, for pairs {bad[:20]}")


def rescale(grads: Grads) -> Grads:
    """Each pair's gradient divided by its largest entry. A pair that the model already gets right by a wide margin
    has a gradient so small that its norm is rounded to 0. The size doesn't matter: it is normalized later anyway."""
    largest = torch.stack([g.abs().amax(dim=1) for g in grads.values()]).amax(dim=0).double()[:, None]
    largest[largest == 0] = 1
    return {n: (g.double() / largest).float() for n, g in grads.items()}


def fit_hessian(processor: GradientProcessor, grads: Grads, device) -> GradientProcessor:
    """processor with the autocorrelation matrix (1/N) G^T G of each module's gradients."""
    fitted = replace(processor, hessians={}, hessians_eigen={})
    hessians = {}
    for name, g in grads.items():
        g = g.to(device)
        hessians[name] = g.T @ g
    n_pairs = len(next(iter(grads.values())))
    process_autocorrelation_matrices(fitted, hessians, n_pairs, {n: g.shape[1] for n, g in grads.items()}, rank=0)
    return fitted


def mix_hessians(train: GradientProcessor, query: GradientProcessor, n_query: int, target_components: int):
    """Mix the query Hessian into the training one (§A.1.3 of the TrackStar paper).

    Returns (mixed processor, weight of the query Hessian).
    """
    # Each module's query Hessian has rank at most n_query
    max_rank = sum(min(n_query, len(h)) for h in query.hessians.values())
    if max_rank < target_components:
        print(f"  Warning: {n_query} measurement pairs give at most {max_rank} nonzero components, fewer than "
              f"target_components={target_components}. The mix will be almost entirely the query Hessian; "
              f"lower --target-components or drop --mix-hessians.")
    lam = compute_lambda(query.hessians_eigen, train.hessians_eigen, target_components)
    hessians = {n: lam * query.hessians[n] + (1 - lam) * h for n, h in train.hessians.items()}
    return replace(train, hessians=hessians, hessians_eigen={}), lam


def score_pairs(train_grads: Grads, query_grads: Grads, hessian: GradientProcessor,
                damping: float, device) -> torch.Tensor:
    """Cosine similarity [1, n_train] of the H^-1/2 preconditioned gradients.

    Query gradients are summed first, as aggregate_query_gradients does in run_ekfac. A pair without any
    gradient left has no direction to compare, and no influence: it scores 0, as in EK-FAC.
    """
    preconditioner = DensePreconditioner.from_processor(
        hessian, inversion_cfg=InversionConfig(damping_factor=damping), power=-0.5, device=device)
    names = list(train_grads)

    def prepare(grads):
        return normalize_and_aggregate_grads(preconditioner.apply(rescale(grads)), names, unit_normalize=True, device=device)

    query = prepare({n: g.sum(0, keepdim=True) for n, g in query_grads.items()})
    train = prepare(train_grads)
    scores = sum(query[n] @ train[n].T for n in names).cpu()
    empty = torch.stack([(g == 0).all(dim=1) for g in train_grads.values()]).all(dim=0).cpu()
    if empty.any():
        print(f"  {int(empty.sum())} of {len(empty)} training pairs have no gradient (the model already gets them right "
              f"by a wide margin): their score is 0")
        scores[:, empty] = 0
    if not scores.isfinite().all():
        raise RuntimeError(f"{int((~scores.isfinite()).sum())} of {scores.numel()} TrackStar scores are NaN or infinite")
    return scores


def run_trackstar(args, ts_args, wrapper, tokenizer, train_dataset, query_datasets, ref_logprobs):
    """TrackStar counterpart of prototype.run_ekfac: {source: scores [1, n_train]}."""
    model = wrapper.model
    model.eval()
    # The hooks form the gradients. Freezing the weights stops backward() from also
    # filling .grad for the whole model; the embeddings then have to start the graph.
    model.requires_grad_(False)
    model.enable_input_require_grads()

    task = AttributionTask(args, wrapper)
    device = next(model.parameters()).device
    processor = GradientProcessor(projection_dim=ts_args.projection_dim, include_bias=True)
    collect = functools.partial(
        collect_pair_gradients, model, modules=task.get_influence_tracked_modules(),
        collate_fn=functools.partial(P.attribution_collate_fn, tokenizer=tokenizer, ref_logprobs=ref_logprobs),
        processor=processor, batch_size=ts_args.batch_size)

    train_grads = collect(train_dataset, task.compute_train_loss, desc="  Training gradients")
    check_finite(train_grads, "training")
    train_hessian = fit_hessian(processor, train_grads, device)

    results = {}
    for source, query_dataset in query_datasets.items():
        query_grads = collect(query_dataset, task.compute_measurement, desc=f"  Query gradients ({source})")
        check_finite(query_grads, f"{source} query")
        hessian = train_hessian
        if ts_args.mix_hessians:
            hessian, lam = mix_hessians(train_hessian, fit_hessian(processor, query_grads, device),
                                        len(query_dataset), ts_args.target_components)
            print(f"  {source}: query Hessian weight {lam:.4f}")
        results[source] = score_pairs(train_grads, query_grads, hessian, ts_args.damping, device)
    return results


def save_results(results, ts_args, train_examples, query_datasets, out_dir) -> None:
    (out_dir / "trackstar_scores.json").write_text(json.dumps({s: v[0].tolist() for s, v in results.items()}))
    for source, scores in results.items():
        ranked = [{"rank": r, "score": scores[0, i].item(), "index": i, "prompt": train_examples[i]["prompt"],
                   "chosen": train_examples[i]["chosen"], "rejected": train_examples[i]["rejected"]}
                  for r, i in enumerate(scores[0].argsort(descending=True).tolist(), start=1)]
        (out_dir / f"trackstar_ranked_rej_{source}.json").write_text(json.dumps(
            {"settings": vars(ts_args), "n_query_pairs": len(query_datasets[source]), "results": ranked}, indent=2))
        P.print_scores("TrackStar", source, scores[0].tolist())
    print(f"  Saved TrackStar scores to {out_dir}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="TrackStar attribution. Also takes every prototype.py flag.",
                                     allow_abbrev=False)
    parser.add_argument("--projection-dim", type=int, default=16,
                        help="each module's gradient is projected to this many rows and columns (0 = no projection)")
    parser.add_argument("--damping", type=float, default=0.1, help="Hessian damping, times its mean eigenvalue")
    parser.add_argument("--mix-hessians", action="store_true",
                        help="mix in the query Hessian; unreliable with few measurement pairs")
    parser.add_argument("--target-components", type=int, default=1000,
                        help="gradient components to downweight with --mix-hessians")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="pairs per batch (two rows each); affects memory and speed, not the scores")
    ts_args, rest = parser.parse_known_args(argv)
    args = P._build_args(rest)

    inputs = P.load_attribution_inputs(args)
    query_datasets = P.build_query_datasets(args, inputs)
    results = run_trackstar(args, ts_args, inputs.wrapper, inputs.tokenizer, inputs.train_dataset,
                            query_datasets, inputs.ref_logprobs)
    save_results(results, ts_args, inputs.train_examples, query_datasets, inputs.out_dir)
    P.record_score_id(inputs.out_dir, "trackstar", inputs, results)
    inputs.wrapper.cleanup()
    return results


if __name__ == "__main__":
    main()
