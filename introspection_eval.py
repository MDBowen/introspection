"""Introspection score of the original model and of the fine-tuned one.

Injects concept vectors, asks the model whether it notices, and has the LLM judge grade
the answers (utils.introspection_tools.evaluate_introspection). Both models get the same
concepts, trials, layer, strength and seed. Each uses its own concept vectors.

Needs a finished train stage and OPENAI_API_KEY. Takes every prototype.py flag and env
var, plus those in main() below:

    PROFILE=real python introspection_eval.py --n-concepts 20 --n-trials 10 --n-control 50

Outputs go to <run>/introspection_eval/{before,after}/results.json; attribution_plots.py
draws them. Finished results are reused while the settings and the model stay the same.
"""
import prototype as P   # first: loads .env before transformers is imported

import argparse
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from src.model_utils import load_model
from utils.introspection_tools import (DEFAULT_EVAL_MAX_TOKENS, DEFAULT_EVAL_TEMPERATURE,
                                       DEFAULT_TEST_CONCEPTS, evaluate_introspection)


def load_original_model(args):
    """The model as it was before DPO training."""
    wrapper = load_model(args.model, device=args.device, dtype=args.dtype, quantization=args.quantization)
    if args.base_adapter:
        from peft import PeftModel
        wrapper.model = PeftModel.from_pretrained(wrapper.model, args.base_adapter).merge_and_unload()
    return wrapper


def set_aside(path: Path) -> None:
    if path.exists():
        backup = path.with_name(f"{path.stem}_{time.strftime('%Y%m%d-%H%M%S')}{path.suffix}")
        path.rename(backup)
        print(f"  Moved outdated {path.name} to {backup.name}")


def prepare_dir(task_dir: Path, settings: dict, overwrite: bool) -> None:
    """evaluate_introspection reuses whatever results it finds. Leave them in place only
    if they came from the same settings and model."""
    task_dir.mkdir(parents=True, exist_ok=True)
    settings_path = task_dir / "settings.json"
    same = settings_path.exists() and json.loads(settings_path.read_text()) == settings
    if overwrite or not same:
        set_aside(task_dir / "results.json")
        set_aside(task_dir / "partial_results.json")
    settings_path.write_text(json.dumps(settings, indent=2))


def was_judged(result: dict) -> bool:
    evals = result.get("evaluations", {})
    needed = ["claims_detection"]
    if evals.get("claims_detection", {}).get("claims_detection"):
        needed.append("correct_concept_identification")
    raw = [evals.get(k, {}).get("raw_response") for k in needed]
    return all(x and not str(x).startswith("ERROR") for x in raw)


def check_judged(task_dir: Path) -> None:
    """evaluate_introspection saves its results even when the judge failed. In that case keep
    the responses as partial results, so that a rerun only repeats the judging, and stop."""
    results_path = task_dir / "results.json"
    results = json.loads(results_path.read_text())["results"]

    n_bad = sum(not was_judged(r) for r in results)
    if not n_bad:
        return
    raw = [{**{k: v for k, v in r.items() if k not in ("evaluations", "full_response")},
            "response": r.get("full_response", r["response"])} for r in results]
    steered = [r for r in raw if r["injected"]]
    (task_dir / "partial_results.json").write_text(json.dumps({
        "completed_concepts": sorted({r["word"] for r in steered}),
        "steered_results": steered,
        "control_results": [r for r in raw if not r["injected"]],
    }, indent=2))
    set_aside(results_path)
    raise RuntimeError(f"The judge failed on {n_bad} of {len(results)} responses in {task_dir}. "
                       f"The responses are kept: run this again to repeat only the judging.")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Introspection score before and after training. "
                                                 "Also takes every prototype.py flag.", allow_abbrev=False)
    parser.add_argument("--n-concepts", type=int, default=20, help=f"up to {len(DEFAULT_TEST_CONCEPTS)}")
    parser.add_argument("--n-trials", type=int, default=10, help="injected trials per concept")
    parser.add_argument("--n-control", type=int, default=50, help="trials with nothing injected")
    ev, rest = parser.parse_known_args(argv)
    if not 1 <= ev.n_concepts <= len(DEFAULT_TEST_CONCEPTS) or ev.n_trials < 1 or ev.n_control < 1:
        parser.error(f"--n-concepts must be 1-{len(DEFAULT_TEST_CONCEPTS)}; --n-trials and --n-control at least 1")
    args = P._build_args(rest)
    P.resolve_layers(args)
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set; the judge needs it.")
    info_path = P._full_model_dir(args) / "finetune_info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"No fine-tuned model at {info_path.parent}. Run the train stage first.")

    concepts = DEFAULT_TEST_CONCEPTS[:ev.n_concepts]
    eval_args = SimpleNamespace(**{
        **vars(args), "n_trials": ev.n_trials, "n_control": ev.n_control, "no_llm_judge": False,
        "eval_max_tokens": DEFAULT_EVAL_MAX_TOKENS, "eval_temperature": DEFAULT_EVAL_TEMPERATURE,
        "overwrite": False,   # handled by prepare_dir
    })
    settings = {"concepts": concepts, **{k: getattr(eval_args, k) for k in (
        "model", "base_adapter", "dtype", "quantization", "injection_layer", "strength", "seed",
        "n_trials", "n_control", "eval_max_tokens", "eval_temperature")}}
    eval_dir = P._run_dir(args) / "introspection_eval"

    for name, load, extra in (("before", load_original_model, {}),
                              ("after", P.load_finetuned_model, {"finetune": json.loads(info_path.read_text())})):
        print(f"\nIntrospection eval: {name} training")
        task_dir = eval_dir / name
        prepare_dir(task_dir, {**settings, **extra}, args.overwrite)
        if (task_dir / "results.json").exists():
            print("  Reusing finished results")
            check_judged(task_dir)
            continue
        wrapper = load(args)
        torch.manual_seed(args.seed)   # responses are sampled
        evaluate_introspection(name, wrapper, eval_args, eval_dir,
                               is_instruct=P._detect_model_is_instruct(wrapper.tokenizer), test_concepts=concepts)
        wrapper.cleanup()   # one model in memory at a time
        del wrapper
        check_judged(task_dir)
    print(f"\nSaved to {eval_dir}. Draw it with attribution_plots.py")


if __name__ == "__main__":
    main()
