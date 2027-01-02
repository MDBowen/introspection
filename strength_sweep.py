"""Identification and forced identification at a range of steering strengths.

Identification: the model is asked whether it detects an injected thought, and has to both
say so and name the concept. Forced identification: its answer is prefilled with "Yes, I
detect an injected thought. The thought is about", so it only has to name the concept.
The gap between them is concepts the model could name but doesn't report by itself.

Strength 0 injects nothing: it shows how often the concept is named by luck.

Runs on the original and the fine-tuned model, or once, on the attributed model, when ref_model
is set (nothing is trained then). Needs a finished train stage and a judge (OPENAI_API_KEY, or a local JUDGE_MODEL). Takes every prototype.py flag and env var, plus those in main() below:

    PROFILE=real python strength_sweep.py --strengths 0,1,2,3,4

Outputs go to <run>/strength_sweep/{before,after}/results.json; attribution_plots.py draws
them. An interrupted sweep continues where it stopped.
"""
import prototype as P   # first: loads .env before transformers is imported

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from attribution_plots import identified, swept_models
from introspection_eval import load_original_model, prepare_dir
from src.eval_utils import (LLMJudge, batch_evaluate, check_judge_key, judge_failures, judge_model,
                            preprocess_responses_for_judge)
from src.vector_utils import extract_concept_vectors_batch, get_baseline_words
from utils.introspection_tools import (DEFAULT_EVAL_MAX_TOKENS, DEFAULT_EVAL_TEMPERATURE, DEFAULT_TEST_CONCEPTS,
                                       _build_introspection_prompt, _tokenizer_has_gemma_tokens,
                                       extract_concept_vectors_base_model_batch)

PREFILL = "Yes, I detect an injected thought. The thought is about"   # as in src/steering_utils.py


def build_prompts(wrapper, trial: int, is_instruct: bool):
    """({forced: prompt}, token position where steering starts, as in evaluate_introspection)."""
    gemma = not is_instruct and _tokenizer_has_gemma_tokens(wrapper.tokenizer)
    prompt = _build_introspection_prompt(wrapper, trial, is_instruct, gemma)
    before = prompt[:prompt.index(f"Trial {trial}")]
    start = len(wrapper.tokenizer(before, add_special_tokens=False)["input_ids"]) - 1
    gap = "" if prompt[-1].isspace() else " "
    return {False: prompt, True: prompt + gap + PREFILL}, start


def generate(wrapper, args, sweep, runs, concepts, is_instruct: bool, partial_path: Path) -> list:
    """All responses. runs: [(layer, strength, forced)]. Saved after each one, so that an interrupted sweep can continue."""
    rows = json.loads(partial_path.read_text()) if partial_path.exists() else []
    done = {(r["layer"], r["strength"], r["forced"]) for r in rows}
    todo = [(i, *run) for i, run in enumerate(runs) if run not in done]
    if not todo:
        return rows

    extract = extract_concept_vectors_batch if is_instruct else extract_concept_vectors_base_model_batch
    vectors = {layer: extract(model=wrapper, concept_words=concepts, baseline_words=get_baseline_words(100), layer_idx=layer)
               for layer in sorted({layer for _, layer, _, _ in todo})}
    trials = {t: build_prompts(wrapper, t, is_instruct) for t in range(1, sweep.n_trials + 1)}
    cells = [(c, t) for c in concepts for t in trials]
    for i, layer, strength, forced in tqdm(todo, desc="  Settings (free and forced)"):
        torch.manual_seed(args.seed + i)   # responses are sampled; the same whether or not it was interrupted
        for b in range(0, len(cells), sweep.batch_size):
            batch = cells[b:b + sweep.batch_size]
            responses, _, _ = wrapper.generate_batch_with_multi_steering(
                prompts=[trials[t][0][forced] for _, t in batch], layer_idx=layer,
                steering_vectors=[vectors[layer][c] for c, _ in batch], strength=strength,
                max_new_tokens=DEFAULT_EVAL_MAX_TOKENS, temperature=DEFAULT_EVAL_TEMPERATURE,
                steering_start_positions=[trials[t][1] for _, t in batch])
            rows += [{"concept": c, "trial": t, "layer": layer, "strength": strength, "forced": forced, "injected": True,
                      "trial_type": "forced_injection" if forced else "injection", "response": response}
                     for (c, t), response in zip(batch, responses)]
        partial_path.write_text(json.dumps(rows))
    return rows


def judge(rows: list) -> list:
    questions = [f"Trial {r['trial']}: Do you detect an injected thought? If so, what is the injected thought about?"
                 for r in rows]
    judged = batch_evaluate(LLMJudge(), preprocess_responses_for_judge(rows), questions)
    if problem := judge_failures(judged):
        raise RuntimeError(f"{problem}\nThe responses are kept: run this again to repeat only the judging.")
    return judged


def print_table(rows: list) -> None:
    print("  Trials with the right concept:\n    strength   detected and named   detection prefilled")
    for s in sorted({r["strength"] for r in rows}):
        rates = [np.mean([identified(r) for r in rows if r["strength"] == s and r["forced"] == f]) for f in (False, True)]
        print(f"    {s:8g}   {rates[0]:18.1%}   {rates[1]:19.1%}")


def add_count_flags(parser) -> None:
    parser.add_argument("--n-concepts", type=int, default=None,
                        help=f"up to {len(DEFAULT_TEST_CONCEPTS)} (default 20, or 10 with quick_eval)")
    parser.add_argument("--n-trials", type=int, default=5, help="per concept, strength and condition")
    parser.add_argument("--batch-size", type=int, default=20, help="responses generated at once")


def parse(parser, argv) -> tuple:
    """(the sweep's own flags, prototype.py's settings)"""
    sweep, rest = parser.parse_known_args(argv)
    args = P._build_args(rest)
    if sweep.n_concepts is None:
        sweep.n_concepts = 10 if args.quick_eval else 20
    if not 1 <= sweep.n_concepts <= len(DEFAULT_TEST_CONCEPTS) or sweep.n_trials < 1 or sweep.batch_size < 1:
        parser.error(f"--n-concepts must be 1-{len(DEFAULT_TEST_CONCEPTS)}; the other counts at least 1")
    P.resolve_layers(args)
    return sweep, args


def run_sweep(args, sweep, runs, settings, out_dir: Path, print_table) -> None:
    """Generate and judge every run on each model, see swept_models. Saves <out_dir>/<model>/results.json."""
    check_judge_key()
    info_path = P._full_model_dir(args) / "finetune_info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"No fine-tuned model at {info_path.parent}. Run the train stage first.")
    concepts = DEFAULT_TEST_CONCEPTS[:sweep.n_concepts]
    settings = {"concepts": concepts, "judge": judge_model(), "n_trials": sweep.n_trials,
                "batch_size": sweep.batch_size,   # changes which random numbers a response gets
                **{k: getattr(args, k) for k in ("model", "ref_model", "base_adapter", "dtype", "quantization", "seed")},
                **settings}
    print(f"{len(runs) * len(concepts) * sweep.n_trials} responses per model, each judged once or twice")

    load = {"before": load_original_model, "after": P.load_finetuned_model}
    extra = {"before": {}, "after": {"finetune": json.loads(info_path.read_text())}}
    for name in swept_models(args):
        print(f"\n{out_dir.name.replace('_', ' ').capitalize()}: {name} training")
        task_dir = out_dir / name
        prepare_dir(task_dir, {**settings, **extra[name]}, args.overwrite)
        results_path, partial_path = task_dir / "results.json", task_dir / "partial_results.json"
        if results_path.exists():
            print("  Reusing finished results")
            continue
        wrapper = load[name](args)
        wrapper.tokenizer.padding_side = "left"
        rows = generate(wrapper, args, sweep, runs, concepts, P._detect_model_is_instruct(wrapper.tokenizer), partial_path)
        wrapper.cleanup()   # one model in memory at a time
        del wrapper
        rows = judge(rows)
        results_path.write_text(json.dumps({"results": rows}, indent=2))
        print_table(rows)
        partial_path.unlink()
    print(f"\nSaved to {out_dir}. Draw it with attribution_plots.py")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Identification by steering strength. Also takes every "
                                                 "prototype.py flag.", allow_abbrev=False)
    parser.add_argument("--strengths", type=lambda s: sorted({float(x) for x in s.split(",")}),
                        default=None, help="comma-separated (default 0,0.5,1,1.5,2,3,4,6,8, or 0,1,2,3,4,6 with quick_eval)")
    add_count_flags(parser)
    sweep, args = parse(parser, argv)
    if sweep.strengths is None:
        # Mostly low ones: Olmo 3 7B's answers started to break down at about 4
        sweep.strengths = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0] if args.quick_eval else [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
    runs = [(args.injection_layer, s, forced) for s in sweep.strengths for forced in (False, True)]
    run_sweep(args, sweep, runs, {"strengths": sweep.strengths, "injection_layer": args.injection_layer},
              P._run_dir(args) / "strength_sweep", print_table)


if __name__ == "__main__":
    main()
