"""Introspection when the concept is injected at different layers.

As strength_sweep.py (same questions, prefill and judge), but it also varies the layer. Use it to
choose injection_layer, whose default of 60% depth comes from the original code. Each layer is
tested at several strengths, because the vectors aren't scaled: the same strength can be a much
bigger push at one layer than at another.

Strength 0 injects nothing, so it is the same at every layer and only runs once.

Runs on the original and the fine-tuned model. With ref_model set nothing is trained by us, and
it runs once: only on model, the one that is attributed. Needs a finished train stage and a judge.
Takes every prototype.py flag and env var, plus those in main() below:

    PROFILE=real python layer_sweep.py --layers 6,12,19,25 --strengths 2,4,8

Choose the layer before the attribution: changing it means redoing the queries and all scores.
Outputs go to <run>/layer_sweep/{before,after}/results.json; attribution_plots.py draws them. An
interrupted sweep continues where it stopped.
"""
import prototype as P   # first: loads .env before transformers is imported

import argparse

import numpy as np

from attribution_plots import best_cell, detected, identified
from strength_sweep import add_count_flags, parse, run_sweep


def default_layers(n_layers: int, used: int) -> list:
    """Six layers from 20% to 90% depth, and the one in use."""
    return sorted({int(n_layers * depth) for depth in np.linspace(0.2, 0.9, 6)} | {used})


def print_table(rows: list) -> None:
    def rates(layer, strength):
        free, forced = ([r for r in rows if r["layer"] == layer and r["strength"] == strength and r["forced"] == f]
                        for f in (False, True))
        return "".join(f"{np.mean(x):>20.1%}" for x in ([detected(r) for r in free], [identified(r) for r in free],
                                                        [identified(r) for r in forced]))

    print(f"    {'layer':>7}{'strength':>10}{'detected':>20}{'detected and named':>20}{'named, prefilled':>20}")
    for layer, strength in sorted({(r["layer"], r["strength"]) for r in rows}, key=lambda c: (c[1] > 0, *c)):
        print(f"    {layer if strength else 'none':>7}{strength:>10g}{rates(layer, strength)}")
    if best := best_cell(rows):
        print(f"  Most detected and named: layer {best[0]}, strength {best[1]:g}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Introspection by injection layer. Also takes every "
                                                 "prototype.py flag.", allow_abbrev=False)
    parser.add_argument("--layers", type=lambda s: sorted({int(x) for x in s.split(",")}), default=None,
                        help="comma-separated (default: 6 from 20%% to 90%% depth, and injection_layer)")
    parser.add_argument("--strengths", type=lambda s: sorted({float(x) for x in s.split(",")}), default=None,
                        help="comma-separated (default: 2,4,8 and strength). 0 is always added")
    add_count_flags(parser)
    sweep, args = parse(parser, argv)

    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(P.MODEL_NAME_MAP.get(args.model, args.model), trust_remote_code=True)
    n_layers = getattr(config, "text_config", config).num_hidden_layers
    layers = sweep.layers or default_layers(n_layers, args.injection_layer)
    if not all(0 <= layer < n_layers for layer in layers):
        parser.error(f"--layers must be from 0 to {n_layers - 1} for {args.model}")
    strengths = [s for s in sweep.strengths or sorted({2.0, 4.0, 8.0, float(args.strength)}) if s != 0]
    if not strengths:
        parser.error("--strengths needs at least one that isn't 0")

    runs = [(layers[0], 0.0, forced) for forced in (False, True)]   # nothing injected: the layer doesn't matter
    runs += [(layer, s, forced) for layer in layers for s in strengths for forced in (False, True)]
    print(f"Layers {', '.join(map(str, layers))} of {n_layers}, strengths {', '.join(f'{s:g}' for s in strengths)}")
    run_sweep(args, sweep, runs, {"layers": layers, "strengths": strengths}, P._run_dir(args) / "layer_sweep",
              print_table, ("after",) if args.ref_model else ("before", "after"))


if __name__ == "__main__":
    main()
