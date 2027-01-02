"""Prototype for concept injection experiments.

Using code from https://github.com/safety-research/introspection-mechanisms/blob/5d5d9b485e293dc766c3a056cfe50283a7e435b6/experiments/01_concept_injection.py

Show a model on concept injection

Create a way to capture behaviour (identification, forced identification)

Use data attribution to capture behaviour on a dummy fine tuning set

Running
-------
Settings start from a profile (PROFILE=smoke|real|olmo1b|..., see PROFILES; default smoke). Env vars named
after a field in upper case override it (LR=2e-5, N_DPO_EXAMPLES=5000), and CLI
flags override both (--lr 2e-5, --n-dpo-examples 5000). See SMOKE below for every
field. RESUME=latest (or --resume-from latest) continues from the newest checkpoint.
STAGE=data|train|queries|attribution|ekfac runs one part of the pipeline (default: all).
Training saves the LoRA adapter and a full merged model (<run>/finetuned/<name>);
attribution reloads that full model.
Outputs go to $OUTPUT_ROOT/<output_dir> (OUTPUT_ROOT defaults to this folder).

Local smoke test (CPU):
    PROFILE=smoke N_DPO_EXAMPLES=6 MAX_SEQ_LEN=256 python prototype.py

vast.ai: rent a 24 GB+ GPU with 64 GB+ RAM, 150 GB of disk (the default is far less) and an
image with torch 2.6 or newer. One or two GPUs are enough for the 1B test. In a bash
terminal or %%bash cells in Jupyter:

    # 1. setup, once per instance
    cd /workspace && git clone -b trackstar <repo> introspection && cd introspection
    python -c "import torch; print('torch==' + torch.__version__)" > /tmp/torch-pin.txt   # keep the image's CUDA build
    pip install -q -r requirements-train.txt -c /tmp/torch-pin.txt
    python -c "import torch; assert torch.cuda.is_available(), 'no GPU'; print(torch.cuda.get_device_name())"
    printf 'OPENAI_API_KEY=...\\nHF_HOME=/workspace/hf\\n' > .env   # not in git. The key is for the LLM judge
    # Or a free judge on the GPU (48 GB+, 30 GB more disk). No key needed, and checked before it is used:
    #   printf 'JUDGE_MODEL=Qwen/Qwen3-14B\\nHF_HOME=/workspace/hf\\n' > .env

    # 2. a small run first, to find any crash cheaply. Its graphs mean nothing.
    OUTPUT_ROOT=/workspace/shakedown python run_all.py --profile olmo1b --n-dpo-examples 60

    # 3. the full run, in the background (survives closing the tab or losing the kernel)
    export OUTPUT_ROOT=/workspace/runs && mkdir -p $OUTPUT_ROOT
    nohup python -u run_all.py --profile olmo1b > $OUTPUT_ROOT/run.log 2>&1 &
    tail -n 20 $OUTPUT_ROOT/run.log      # each step has its own log, named there

    # With a 48 GB+ GPU, --profile test_ekfac_spedup in steps 2 and 3 makes EK-FAC faster. Give it its
    # own OUTPUT_ROOT: both profiles use the same folder names, so it would replace olmo1b's results.

    # 4. before destroying the instance: copy $OUTPUT_ROOT back, without attribution/kronfluence (~36 GB)

The steps of run_all.py by hand, with the same profile and overrides each time:

    PROFILE=real python prototype.py                 # train, probe and EK-FAC
    PROFILE=real python trackstar_attribution.py     # third attribution method
    PROFILE=real python introspection_eval.py        # introspection score before / after training
    PROFILE=real python strength_sweep.py            # identification vs forced identification by strength
    PROFILE=real python layer_sweep.py               # optional: which layer to inject at? Best before the attribution
    PROFILE=real python judge_ablation.py            # optional: do other judges give the same results?
    PROFILE=real python validate_attribution.py      # optional: retrain on each method's top and bottom examples
    PROFILE=real python attribution_plots.py         # graphs and top / bottom example files

Another model: MODEL=olmo_7b_sft (or --model olmo_7b_sft) for every command above. Its
outputs go to <output_dir>/<model>. Another DPO dataset: --hf-dataset-name owner/name, with its
outputs in <output_dir>/<model>/<owner_name>. For large models see "Attribution cost" in SMOKE.

A model that is already trained: set ref_model to the model it was trained from. Nothing is trained then. The
train step only saves ref_model's log-probs for the DPO loss, "before" is ref_model and "after" is model, and the
attribution is of model. hf_dataset_name must be the data it was trained on. Olmo 3 7B before and after Ai2's DPO:
    python run_all.py --profile olmo3_7b_no_post_train
Rent an 80 GB GPU, 350 GB of disk and 200 GB of RAM (calculated, not measured). Do a small run first, as in step 2.
--profile olmo3_7b_quick is a cheaper version of it: half the pairs, half the layers and a smaller strength sweep.
--profile olmo3_32b_quick is that for Olmo 3.1 32B. Rent a 141 GB GPU (H200) and, calculated, 350 GB of disk with
run_all.py --no-attribution, or 700 GB of disk and 380 GB of RAM with the attribution.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))   # so `src.` imports work from any working directory

# Load .env before transformers/datasets are imported, so HF_HOME, HF_TOKEN and
# OUTPUT_ROOT set there take effect. Variables already in the environment win.
# Hugging Face reads HF_TOKEN from the environment by itself; no login call needed.
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

import argparse
import functools
import hashlib
import json
import logging
import math
import random
import re
import shutil
import time
from types import SimpleNamespace
from typing import Dict, List

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from transformers import AutoTokenizer as _AutoTok

from kronfluence.analyzer import Analyzer, prepare_model
from kronfluence.utils.dataset import DataLoaderKwargs
from kronfluence.arguments import FactorArguments
from kronfluence.utils.common.factor_arguments import all_low_precision_factor_arguments
from kronfluence.utils.common.score_arguments import all_low_precision_score_arguments
from kronfluence.arguments import ScoreArguments

from utils.kronfluence_utils import AttributionTask, _parse_layers

from src.model_utils import MODEL_NAME_MAP
from src.model_utils import load_model

from src.eval_utils import judge_model
from utils.introspection_tools import introspective_examples, attribution_examples, written_examples
from utils.model_utils import _compute_dpo_logprobs
from utils.probe_based import run_test_attribution, datapoints_from_examples

from transformers import DataCollatorForSeq2Seq

_MODEL_IS_INSTRUCT = False
_MODEL_HAS_GEMMA_TOKENS = False
_MODEL_TOKENIZER = None

DEFAULT_DATASET = "allenai/Dolci-Instruct-DPO"   # what Ai2 used to train Olmo 3 7B Instruct from SFT to DPO
DEFAULT_N_DPO = 100   # DPO pairs in the real profile; override with N_DPO_EXAMPLES / --n-dpo-examples

### Config

# Defaults from the original 03f_dpo_mechanism_ablation.py `train` subcommand
# (DEFAULT_* constants, lines 196-240; argparse, lines 3318-3350), scaled down
# for a CPU smoke test. REAL below restores the values for an actual run.
SMOKE = dict(
    # Model loading
    model="Qwen/Qwen2.5-0.5B",      # a Hugging Face path or a short name from MODEL_NAME_MAP (src/model_utils.py),
                                    # e.g. "olmo_7b_sft" or "olmo_sft" (32B). original: "gemma3_27b_pt"
    device="auto",                  # "auto" = cuda if available, else cpu
    dtype="float32",                # forced to float32 on cpu
    quantization=None,              # None, "8bit" or "4bit" (bitsandbytes needs a GPU)
    output_dir="analysis/03f_dpo_mechanism_ablation",   # relative to OUTPUT_ROOT
    tasks=None,

    # DPO pairs to train on and attribute: any Hugging Face dataset with "chosen" and "rejected" columns.
    # Each one other than this default gets its own run folder, see _run_dir
    hf_dataset_name=DEFAULT_DATASET,

    skip_multi_turn=False,          # leave out pairs with more than one question (about 4% of Dolci): only the first
                                    # question is used, and the answer is to the last. Always left out of other datasets

    ref_model = None,

    # LoRA
    lora_rank=8,
    lora_alpha=16,

    # Optimisation
    lr=1e-4,                        # raised so the loss visibly moves in a few steps
    epochs=1,
    train_batch_size=1,
    gradient_accumulation=2,        # effective batch = train_batch_size * this
    max_seq_len=512,

    # DPO
    dpo_beta=0.1,                   # strength of the implicit KL constraint
    kl_lambda=0.1,
    n_dpo_examples=20,              # 0 = all; 20 -> 18 train / 2 test

    # Mid-training introspection eval (0 = off)
    eval_introspection_every=0,
    injection_layer=-1,             # layer the concept vector is extracted at and injected into. -1 = 60% depth:
                                    # 14 for Qwen2.5-0.5B, 19 for Olmo 3 7B, 38 for 32B, 37 for Gemma 3 27B (as in the original)
    strength=4.0,

    # Probe-based attribution: layer whose activations build the behaviour vector and
    # score the pairs. Kept apart from injection_layer: there the activations mostly
    # reflect the injected vector itself, not the model's response to it.
    pba_layer=-1,                   # -1 = 85% depth: 20 for Qwen2.5-0.5B, 27 for Olmo 3 7B, 54 for 32B

    # Reproducibility: seeds the DPO subsample, the train/test split, the LoRA init and the batch order
    seed=0,

    # Checkpointing and validation. In optimizer steps: N > 0 = every N steps,
    # 0 = auto (about 5 times per run), -1 = only at the end.
    save_every=1,
    eval_every=-1,
    max_checkpoints=5,
    max_val_batches=0,              # 0 = the whole test split

    resume_from=None,               # checkpoint dir, its name (step_12) or "latest"
    base_adapter=None,
    overwrite=False,                # rebuild data.json and the reference-logprob cache

    # Which part of the pipeline to run: all | data | train | queries | attribution | ekfac
    # (train also prepares data if missing; queries only generates the query pairs, which
    # attribution otherwise does itself; ekfac is attribution without the probe; these need a finished train stage)
    stage="all",
    attribution_split="train",      # which data.json split perform_attribution scores
    # Rejected side of the EK-FAC measurement pairs: "steered" (a steered response that
    # missed the thought), "control" (the unsteered response) or "both" (one score set each)
    measurement_rejected="both",

    # Query examples: "model" = the model's own responses, sorted by the judge; "written" = fixed
    # answers, for models that don't introspect; "auto" = written if a rejected source
    # has fewer than min_measurement_pairs of the model's own
    measurement_source="auto",
    min_measurement_pairs=10,
    quick_eval=False,               # fewer concepts and strengths in strength_sweep.py and layer_sweep.py. The before/after
                                    # score and the query examples for attribution stay the same
    eval_n_control=50,              # trials with nothing injected per model in introspection_eval.py: the false positive rate
    measurement_strengths=None,     # e.g. "2,4,8": collect and score queries at several strengths. None = just `strength`

    # Attribution cost. EK-FAC needs a matrix per module dimension: about 70 GB in total for
    # Olmo 3 7B and 650 GB for 32B, once on the GPU and more than twice that on disk.
    attribution_methods="probe,ekfac",   # what prototype.py runs; TrackStar has its own script
    attribution_layers="all",       # decoder layers EK-FAC and TrackStar score: "all", "20" or "20-31"
    ekfac_partitions=1,             # split the modules into this many passes: less GPU memory, more time
    ekfac_shard=None,               # "1/2": EK-FAC on the first half of attribution_layers only, for one of two GPUs. The
                                    # shares are added up once all are done. run_all.py sets this if it has several GPUs
    ekfac_batch_size=16,            # pairs per batch (two rows each)
    ekfac_fit_examples=0,           # fit the factors on this many training pairs (0 = all). Every pair is still scored
    ekfac_tf32=False,               # faster, slightly less precise float32 matrix products on the GPU
)

REAL = {
    **SMOKE,
    "dtype": "bfloat16",
    "lora_rank": 64,
    "lora_alpha": 128,
    "lr": 1e-5,
    "gradient_accumulation": 8,
    "max_seq_len": 2048,
    "n_dpo_examples": DEFAULT_N_DPO,
    "save_every": 0,
    "eval_every": 0,
}

# Full test of the pipeline on one 24 GB+ GPU; run it with run_all.py
OLMO1B = {
    **REAL,
    "model": "olmo2_1b_sft",
    "n_dpo_examples": 2000,         # about 1800 to train on, 225 optimizer steps
    "lr": 5e-5,                     # raised so that a run this short has a visible effect
    "ekfac_partitions": 2,
    "ekfac_batch_size": 2,
}

# The same training as olmo1b with a faster EK-FAC. Needs a 48 GB GPU.
TEST_EKFAC_SPEDUP = {
    **OLMO1B,
    "ekfac_fit_examples": 500,
    "ekfac_tf32": True,
    "measurement_rejected": "steered",   # one query set, for every method: no control comparison
    "ekfac_partitions": 1,
}

# Ai2's own DPO model against the SFT model it was trained from. Nothing is trained here.
OLMO3_7B_no_post_train = {
    **REAL,
    "model": "olmo_7b_dpo",        # "after", and the model we attribute
    "ref_model": "olmo_7b_sft",    # "before", and the reference in the DPO loss
    "n_dpo_examples": 2000,         # a sample of the 260,000 pairs; about 1800 are scored
    "ekfac_partitions": 6,
    "ekfac_batch_size": 1,          # a long pair takes up to 24 GB for the backward pass
    "ekfac_fit_examples": 500,      # faster; every pair is still scored
    "ekfac_tf32": True,
    'output_dir':"analysis/compare_olmo_7b",   # relative to OUTPUT_ROOT

}

# A quicker version, with its own folder. The before/after score is as in the full version
OLMO3_7B_QUICK = {
    **OLMO3_7B_no_post_train,
    "n_dpo_examples": 1000,         # about 900 are scored
    "skip_multi_turn": True,
    "measurement_rejected": "steered",   # one query set: no control comparison
    "attribution_layers": "16-31",  # EK-FAC and TrackStar see the second half of the model only
    "ekfac_partitions": 2,          # fewer are enough for half the layers
    "quick_eval": True,
    "output_dir": "analysis/compare_olmo_7b_quick",
}

# The same comparison with the 32B models. Needs a 141 GB GPU (H200)
OLMO3_32B_QUICK = {
    **OLMO3_7B_QUICK,
    "model": "olmo_dpo",
    "ref_model": "olmo_sft",
    "injection_layer": 24,          # of 64. A guess: 7B noticed the most at 12 of 32. Check it with layer_sweep.py
    "strength": 3.0,                # also from 7B, whose answers broke down from about 4
    "attribution_layers": "48-63",  # the last quarter: earlier ones also need more memory for the backward pass
    "ekfac_partitions": 8,
    "eval_n_control": 200,          # as many as with a concept injected: a more precise false positive rate
    "output_dir": "analysis/compare_olmo_32b_quick",
}

PROFILES = {"smoke": SMOKE, "real": REAL, "olmo1b": OLMO1B, "test_ekfac_spedup": TEST_EKFAC_SPEDUP, "olmo3_7b_no_post_train": OLMO3_7B_no_post_train,
            "olmo3_7b_quick": OLMO3_7B_QUICK, "olmo3_32b_quick": OLMO3_32B_QUICK}
_ENV_ALIASES = {"resume_from": ["RESUME"]}   # extra env var names, checked after the field's own


def _cast(raw: str, default, name: str):
    """Convert an env var / CLI string to the type of the field's default."""
    if raw.strip().lower() in ("", "none", "null"):
        return None
    if isinstance(default, bool):
        if raw.lower() in ("1", "true", "yes", "on"):
            return True
        if raw.lower() in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"{name}: expected a boolean, got {raw!r}")
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    return raw


def _build_args(argv=None, quiet=False) -> SimpleNamespace:
    """Profile, then env vars, then CLI flags; each overrides the one before.

    argv=None reads sys.argv; pass [] to ignore the command line (e.g. in a notebook).
    """
    parser = argparse.ArgumentParser(description="DPO prototype. Every field of SMOKE is a flag.")
    parser.add_argument("--profile", default=None, choices=sorted(PROFILES))
    for key in SMOKE:
        text = f"Hugging Face path or one of: {', '.join(MODEL_NAME_MAP)}" if key == "model" else None
        parser.add_argument("--" + key.replace("_", "-"), dest=key, default=None, type=str, help=text)
    cli, unknown = parser.parse_known_args(argv)
    if unknown and not quiet and "ipykernel" not in sys.modules:
        print(f"Ignoring unknown arguments: {unknown}")

    profile = (cli.profile or os.environ.get("PROFILE", "smoke")).lower()
    if profile not in PROFILES:
        raise ValueError(f"PROFILE must be one of {sorted(PROFILES)}, got {profile!r}")
    base = PROFILES[profile]
    cfg = dict(base)

    for key, default in base.items():
        for env_name in (key.upper(), *_ENV_ALIASES.get(key, ())):
            if env_name in os.environ:
                cfg[key] = _cast(os.environ[env_name], default, key)
        if getattr(cli, key) is not None:
            cfg[key] = _cast(getattr(cli, key), default, key)

    if cfg["device"] == "auto":
        cfg["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    if cfg["device"] == "cpu" and cfg["dtype"] != "float32":
        if not quiet:
            print(f"Device is cpu: using float32 instead of {cfg['dtype']}")
        cfg["dtype"] = "float32"

    cfg["profile"] = profile
    return SimpleNamespace(**cfg)


# For interactive use (`import prototype as P; P.ARGS`): profile + env vars only.
ARGS = _build_args(argv=[], quiet=True)


def _output_root() -> Path:
    return Path(os.environ.get("OUTPUT_ROOT", ROOT)).expanduser()


def _run_dir(args) -> Path:
    """Each model and dataset has its own run folder, so that they don't overwrite each other's
    adapter and scores: <output_dir>/<model>/<dataset>. The default model and the default
    dataset add no folder, as earlier runs are there."""
    path = _output_root() / args.output_dir
    for name, default in ((args.model, SMOKE["model"]), (args.hf_dataset_name, DEFAULT_DATASET)):
        if name != default:
            path = path / name.replace("/", "_")
    return path


def resolve_layers(args) -> None:
    """Replace a layer of -1 by its depth in the chosen model. Only reads the model's config."""
    depths = {"injection_layer": 0.6, "pba_layer": 0.85}
    if all(getattr(args, k) >= 0 for k in depths):
        return
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(MODEL_NAME_MAP.get(args.model, args.model), trust_remote_code=True)
    n_layers = getattr(config, "text_config", config).num_hidden_layers
    for key, depth in depths.items():
        if getattr(args, key) < 0:
            setattr(args, key, int(depth * n_layers))
    print(f"{args.model}: {n_layers} layers, injection_layer={args.injection_layer}, pba_layer={args.pba_layer}")


def _full_model_dir(args) -> Path:
    """Where finetune saves the merged (base + LoRA) model.

    The folder is named after the model (e.g. .../finetuned/Qwen2.5-0.5B) because
    ModelWrapper infers the model family ("qwen", "gemma", ...) from the name it is
    given, and that controls its architecture-specific patches.
    """
    return _run_dir(args) / "finetuned" / Path(args.model).name


### Helper functions
def _detect_model_is_instruct(tokenizer):
    """Auto-detect if model is instruct (has chat template) or base.

    Also detects Gemma base models that have <start_of_turn>/<end_of_turn>
    special tokens in their vocabulary.
    """
    global _MODEL_IS_INSTRUCT, _MODEL_HAS_GEMMA_TOKENS, _MODEL_TOKENIZER
    _MODEL_TOKENIZER = tokenizer
    _MODEL_IS_INSTRUCT = (
        hasattr(tokenizer, 'chat_template')
        and tokenizer.chat_template is not None
    )
    _MODEL_HAS_GEMMA_TOKENS = False
    if not _MODEL_IS_INSTRUCT:
        try:
            ids = tokenizer.encode('<start_of_turn>', add_special_tokens=False)
            if len(ids) == 1:
                _MODEL_HAS_GEMMA_TOKENS = True
        except Exception:
            pass
    return _MODEL_IS_INSTRUCT

def _get_model_turn_marker() -> str:
    """Get the marker that indicates where the model's response begins."""
    if _MODEL_IS_INSTRUCT and _MODEL_TOKENIZER is not None:
        messages = [{"role": "user", "content": "test"}]
        prompt = _MODEL_TOKENIZER.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        for role_name in ("assistant", "model"):
            idx = prompt.rfind(role_name)
            if idx >= 0:
                for start in range(idx, -1, -1):
                    if prompt[start] in '<\n':
                        if prompt[start] == '<':
                            return prompt[start:len(prompt)]
                        break
                return prompt[idx:]
        return "assistant"
    elif _MODEL_HAS_GEMMA_TOKENS:
        return "<start_of_turn>model\n"
    else:
        return "Assistant:"

def _format_prompt(bos_token: str, user_text: str) -> str:
    """Format a prompt for the current model (auto-dispatches base vs instruct)."""
    if _MODEL_IS_INSTRUCT and _MODEL_TOKENIZER is not None:
        messages = [{"role": "user", "content": user_text}]
        return _MODEL_TOKENIZER.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
    elif _MODEL_HAS_GEMMA_TOKENS:
        return (bos_token
                + f"<start_of_turn>user\n{user_text}<end_of_turn>\n"
                + "<start_of_turn>model\n")
    else:
        return bos_token + f"User: {user_text}\n\nAssistant:"

def _format_base_model_prompt(bos_token: str, user_text: str) -> str:
    """Format a prompt -- dispatches to instruct format if model has chat template."""
    return _format_prompt(bos_token, user_text)


def categorize_dpo_example(prompt_id: str, prompt_text: str) -> str:
    """Assign a domain category to a DPO example (not ported yet)."""
    raise NotImplementedError(
        "Domain filtering needs _get_dpo_source, SOURCE_DOMAIN_MAP and "
        "_categorize_by_keywords from the original repo, which aren't ported yet."
    )


def _load_preference_dataset(name: str):
    """The training split of a dataset with "chosen" and "rejected" columns."""
    from datasets import get_dataset_split_names, load_dataset
    try:
        ds = load_dataset(name, split="train")
    except ValueError:   # no such split; some call it e.g. "train_prefs"
        splits = get_dataset_split_names(name)
        split = next((s for s in splits if s.startswith("train")), None)
        if split in (None, "train"):
            raise
        print(f"    {name} has no train split: using {split}")
        ds = load_dataset(name, split=split)
    if missing := {"chosen", "rejected"} - set(ds.column_names):
        raise ValueError(f"{name} has no {' or '.join(sorted(missing))} column, so it isn't a DPO dataset. "
                         f"Its columns: {', '.join(ds.column_names)}")
    return ds


def _conversation(sample: Dict, side: str, name: str) -> List[Dict]:
    """The chosen or rejected conversation as [{"role", "content"}]. The column can hold:

    - the whole conversation as messages (Dolci, UltraFeedback)
    - only the answer, as messages or text, with the question in its own column
    - the whole conversation as "\\n\\nHuman: ... \\n\\nAssistant: ..." text (Anthropic/hh-rlhf)
    """
    def messages(value, role):
        if isinstance(value, str):
            return [{"role": role, "content": value}]
        if not all(isinstance(m, dict) and {"role", "content"} <= set(m) for m in value):
            raise ValueError(f"{name}: can't read its {side!r} column, expected text or messages with a role and content")
        return list(value)

    answer = sample[side]
    if not answer:
        return []
    question = next((sample[k] for k in ("prompt", "question", "instruction", "input") if sample.get(k)), None)
    if isinstance(answer, str) and not question and "\n\nHuman:" in answer:
        turns = re.split(r"\n\n(Human|Assistant):", answer)[1:]
        return [{"role": {"Human": "user", "Assistant": "assistant"}[who], "content": text.strip()}
                for who, text in zip(turns[::2], turns[1::2])]
    answer = messages(answer, "assistant")
    if any(m["role"] == "user" for m in answer):
        return answer
    if not question:
        raise ValueError(f"{name}: found no question for its {side!r} answers. Columns: {', '.join(sample)}")
    return messages(question, "user") + answer


def generate_task_data_dpo_external(
    bos_token: str,
    n_examples: int = 0,
    exclude_type: str = None,
    dpo_exclude_domains: list = None,
    dpo_include_domains: list = None,
    hf_dataset_name: str = DEFAULT_DATASET,
    seed: int = 0,
    skip_multi_turn: bool = False,
    **kwargs,
) -> List[Dict]:
    """DPO pairs from a preference dataset on Hugging Face. See _conversation for the formats it can have.

    The default, allenai/Dolci-Instruct-DPO, has pre-computed pairs with a large quality gap:
    - Chosen: Qwen3-32B (strong instruct model)
    - Rejected: Qwen3-0.6B (weak model)
    """
    if dpo_exclude_domains or dpo_include_domains:
        categorize_dpo_example("", "")   # raises NotImplementedError before any download

    from collections import Counter

    ds = _load_preference_dataset(hf_dataset_name)
    print(f"    {hf_dataset_name}: {len(ds)} total samples")

    if n_examples > 0:
        ds = ds.shuffle(seed=seed)   # the loop below stops once it has n_examples

    if exclude_type:
        ds = ds.filter(lambda x: x['preference_type'] != exclude_type)
        print(f"    Excluding type '{exclude_type}' -> {len(ds)} remaining")

    examples = []
    skipped = 0

    for sample in tqdm(ds, desc="  DPO external"):
        if 0 < n_examples <= len(examples):
            break
        chosen_msgs = _conversation(sample, "chosen", hf_dataset_name)
        rejected_msgs = _conversation(sample, "rejected", hf_dataset_name)

        if len(chosen_msgs) < 2 or len(rejected_msgs) < 2:
            skipped += 1
            continue

        # Only the first question is used as the prompt, so the last answer of a longer conversation
        # doesn't belong to it. Dolci's few are kept by default: leaving them out changes which pairs are drawn.
        if (skip_multi_turn or hf_dataset_name != DEFAULT_DATASET) and sum(m["role"] == "user" for m in chosen_msgs) > 1:
            skipped += 1
            continue

        user_prompt = next((m["content"] for m in chosen_msgs if m["role"] == "user"), None)
        chosen_response = chosen_msgs[-1]['content']
        rejected_response = rejected_msgs[-1]['content']

        if not user_prompt or not chosen_response or not rejected_response:
            skipped += 1
            continue

        # Truncate long responses to avoid OOM during training
        chosen_response = chosen_response[:1500]
        rejected_response = rejected_response[:1500]

        formatted_prompt = _format_base_model_prompt(bos_token, user_prompt[:500])

        examples.append({
            "prompt_idx": -1,
            "prompt": user_prompt[:500],
            "formatted_prompt": formatted_prompt,
            "chosen": (" " + chosen_response) if not chosen_response.startswith(" ") else chosen_response,
            "rejected": (" " + rejected_response) if not rejected_response.startswith(" ") else rejected_response,
            "type": "preference_pair",
            "preference_type": next((sample[k] for k in ("preference_type", "dataset_source", "source") if sample.get(k)), "unknown"),
        })

    if n_examples > 0:
        if len(examples) < n_examples:
            print(f"    Warning: only {len(examples)} usable pairs, fewer than the {n_examples} asked for")
        examples = examples[:n_examples]

    print(f"  DPO external: {len(examples)} preference pairs (skipped {skipped})")
    if examples:
        text = examples[0]["formatted_prompt"] + examples[0]["chosen"] + _MODEL_TOKENIZER.eos_token
        print(f"  Example pair: {text if len(text) <= 600 else text[:300] + ' [...] ' + text[-300:]}")
        pref_types = Counter(e['preference_type'] for e in examples)
        print(f"    Preference types: {dict(pref_types)}")

    return examples

### Training functions

def _every(n: int, total_steps: int):
    """Interval convention for save_every / eval_every: N > 0, 0 = auto, -1 = end only (None)."""
    if n > 0:
        return n
    if n == 0:
        return max(1, total_steps // 5)
    return None


class DPODataset(Dataset):
    """Tokenized chosen/rejected pairs; labels are -100 up to the start of the response."""

    def __init__(self, examples, tokenizer, model_turn_marker, max_length=2048):
        self.examples = examples
        self.tokenizer = tokenizer
        self.model_turn_marker = model_turn_marker
        self.max_length = max_length

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        prompt = ex["formatted_prompt"]

        chosen_full = prompt + ex["chosen"] + self.tokenizer.eos_token
        rejected_full = prompt + ex["rejected"] + self.tokenizer.eos_token

        chosen_tok = self.tokenizer(
            chosen_full, return_tensors="pt", add_special_tokens=False,
            max_length=self.max_length, truncation=True,
        )
        rejected_tok = self.tokenizer(
            rejected_full, return_tensors="pt", add_special_tokens=False,
            max_length=self.max_length, truncation=True,
        )

        chosen_ids = chosen_tok["input_ids"].squeeze(0)
        rejected_ids = rejected_tok["input_ids"].squeeze(0)

        # Count prompt tokens rather than search for the turn marker: a response that starts with
        # a newline merges with the marker's own, and the prompt would then not be masked.
        n_prompt = len(self.tokenizer(prompt, add_special_tokens=False)["input_ids"])

        def _make_labels(ids):
            labels = ids.clone()
            labels[:n_prompt] = -100
            return labels

        return {
            "chosen_input_ids": chosen_ids,
            "chosen_labels": _make_labels(chosen_ids),
            "rejected_input_ids": rejected_ids,
            "rejected_labels": _make_labels(rejected_ids),
            "example_idx": idx,
        }


def dpo_collate_fn(batch, tokenizer):
    # Right-pads chosen and rejected sequences to the longest in the batch so they stack
    # into tensors. Padded positions get label -100 (ignored) and attention mask 0.
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    def _pad_field(field_name):
        tensors = [b[field_name] for b in batch]
        max_len = max(t.shape[0] for t in tensors)
        fill = -100 if "labels" in field_name else pad_id
        padded = torch.full((len(batch), max_len), fill, dtype=torch.long)
        mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        for i, t in enumerate(tensors):
            padded[i, :t.shape[0]] = t
            mask[i, :t.shape[0]] = 1
        return padded, mask

    chosen_ids, chosen_mask = _pad_field("chosen_input_ids")
    chosen_labels, _ = _pad_field("chosen_labels")
    rejected_ids, rejected_mask = _pad_field("rejected_input_ids")
    rejected_labels, _ = _pad_field("rejected_labels")

    return {
        "chosen_input_ids": chosen_ids, "chosen_labels": chosen_labels,
        "chosen_attention_mask": chosen_mask,
        "rejected_input_ids": rejected_ids, "rejected_labels": rejected_labels,
        "rejected_attention_mask": rejected_mask,
        "example_indices": [b["example_idx"] for b in batch],
    }


def dpo_attribution_collate_fn(batch, tokenizer, ref_logprobs):
    """Collate B pairs into 2B rows (all chosen, then all rejected) for kronfluence.

    One set of rows means one forward pass and one attention mask per batch.
    Split per-row results back into pairs with `chosen, rejected = x.chunk(2)`.
    ref_logprobs maps example_idx -> (chosen, rejected) reference log-probs.
    """
    rows = [
        {
            "input_ids": b[f"{side}_input_ids"].tolist(),
            "attention_mask": [1] * len(b[f"{side}_input_ids"]),
            "labels": b[f"{side}_labels"].tolist(),
        }
        for side in ("chosen", "rejected") for b in batch
    ]
    out = dict(DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100)(rows))
    indices = [b["example_idx"] for b in batch]
    out["ref_chosen_logprobs"] = torch.tensor([ref_logprobs[i][0] for i in indices])
    out["ref_rejected_logprobs"] = torch.tensor([ref_logprobs[i][1] for i in indices])
    out["example_indices"] = torch.tensor(indices)
    return out


def dpo_measurement_collate_fn(batch, tokenizer):
    """Collate measurement pairs (from attribution_examples) into 2B rows, like
    dpo_attribution_collate_fn, plus per-row steering vectors and start positions.

    Right padding keeps prompt token positions absolute, so the start positions
    computed from the prompt alone stay valid. A rejected row is steered only if
    steer_rejected; otherwise its vector is zero.
    """
    rows = [
        {
            "input_ids": b[f"{side}_input_ids"].tolist(),
            "attention_mask": [1] * len(b[f"{side}_input_ids"]),
            "labels": b[f"{side}_labels"].tolist(),
        }
        for side in ("chosen", "rejected") for b in batch
    ]
    out = dict(DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100)(rows))
    chosen_vecs = [b["steering_vec"] for b in batch]
    rejected_vecs = [v if b["steer_rejected"] else torch.zeros_like(v) for v, b in zip(chosen_vecs, batch)]
    out["steering_vecs"] = torch.stack(chosen_vecs + rejected_vecs)
    out["steering_strengths"] = torch.tensor([float(b["strength"]) for b in batch] * 2)
    out["steering_start_pos"] = torch.tensor([b["steering_start_pos"] for b in batch] * 2, dtype=torch.long)
    out["ref_chosen_logprobs"] = torch.tensor([b["ref_chosen_logprobs"] for b in batch])
    out["ref_rejected_logprobs"] = torch.tensor([b["ref_rejected_logprobs"] for b in batch])
    return out


def pair_scores(scores: torch.Tensor, n_pairs: int, batch_size: int) -> torch.Tensor:
    """Fold kronfluence's per-row train scores [Q, 2N] into per-pair scores [Q, N].

    dpo_attribution_collate_fn lays each batch of b pairs out as b chosen rows then
    b rejected rows, and kronfluence scores every row. A pair's loss gradient is the
    sum of its two rows' gradients, so its score is the sum of the two row scores.
    """
    out, col = [], 0
    for start in range(0, n_pairs, batch_size):
        b = min(batch_size, n_pairs - start)
        out.append(scores[:, col:col + b] + scores[:, col + b:col + 2 * b])
        col += 2 * b
    if col != scores.shape[1]:
        raise ValueError(f"Expected {col} train score columns for {n_pairs} pairs, got {scores.shape[1]}")
    return torch.cat(out, dim=1)


def attribution_collate_fn(batch, tokenizer, ref_logprobs):
    """Kronfluence uses one collate fn for train and query data: dispatch on the items."""
    if "steering_vec" in batch[0]:
        return dpo_measurement_collate_fn(batch, tokenizer)
    return dpo_attribution_collate_fn(batch, tokenizer, ref_logprobs)


def _filter_fitting(examples, tokenizer, max_seq_len):
    """Drop pairs whose prompt fills max_seq_len.

    They have no response tokens left after truncation, so their loss is a
    constant ln 2 with zero gradient.
    """
    return [
        ex for ex in examples
        if len(tokenizer(ex["formatted_prompt"], add_special_tokens=False)["input_ids"]) < max_seq_len - 1
    ]


def _ref_fingerprint(args, train_examples) -> str:
    """Identifies the model and data a reference-logprob cache was computed for.

    The cache is keyed by position in train_examples, so it is only valid for
    exactly the same examples in the same order (and the same model).
    """
    # The old label masking went wrong for these, so log-probs cached with it can't be reused
    marker = _get_model_turn_marker()
    remasked = any(ex[s].lstrip(" ").startswith("\n") or marker in ex[s]
                   for ex in train_examples for s in ("chosen", "rejected"))
    return hashlib.sha256(json.dumps(
        [ args.ref_model or args.model, args.max_seq_len] + (["labels-v2"] if remasked else [])
        + [[ex["formatted_prompt"], ex["chosen"], ex["rejected"]] for ex in train_examples]
    ).encode()).hexdigest()


def _load_ref_logprobs(args, adapter_dir: Path, train_examples) -> Dict[int, tuple]:
    """Load the reference log-probs cached by training: {example_idx: (chosen, rejected)}.

    The merged fine-tuned model has no adapter to switch off, so attribution
    can't recompute them and needs a cache that matches train_examples.
    """
    cache_path = adapter_dir / "ref_logprobs_cache.json"
    fingerprint_path = adapter_dir / "ref_logprobs_cache.fingerprint"
    if not (cache_path.exists() and fingerprint_path.exists()):
        raise FileNotFoundError(f"No complete reference logprob cache in {adapter_dir}. Run the train stage first.")
    if fingerprint_path.read_text().strip() != _ref_fingerprint(args, train_examples):
        raise ValueError(f"The reference logprob cache in {adapter_dir} was built with a different model, "
                         f"max_seq_len or training data. Re-run the train stage.")
    cache = {int(k): tuple(v) for k, v in json.loads(cache_path.read_text()).items()}
    if set(cache) != set(range(len(train_examples))):
        raise ValueError(f"The reference logprob cache in {adapter_dir} has {len(cache)} entries "
                         f"for {len(train_examples)} training examples. Re-run the train stage with --overwrite.")
    return cache


def compute_ref_logprobs(args, wrapper, tokenizer, train_examples) -> Dict[int, tuple]:
    """{example_idx: (chosen, rejected)} log-probs under wrapper.model, the reference in the DPO loss."""
    dataset = DPODataset(train_examples, tokenizer, _get_model_turn_marker(), args.max_seq_len)
    loader = DataLoader(dataset, batch_size=4, shuffle=False,
                        collate_fn=functools.partial(dpo_collate_fn, tokenizer=tokenizer))
    device = wrapper._get_input_device()

    def logprobs(batch, side):
        return _compute_dpo_logprobs(wrapper.model, batch[f"{side}_input_ids"].to(device),
                                     batch[f"{side}_labels"].to(device),
                                     batch[f"{side}_attention_mask"].to(device)).tolist()

    pairs = []
    with torch.no_grad():
        for batch in tqdm(loader, desc="  Ref logprobs"):
            pairs += zip(logprobs(batch, "chosen"), logprobs(batch, "rejected"))
    return dict(enumerate(pairs))


def save_ref_logprobs(args, adapter_dir: Path, train_examples, ref_logprobs) -> None:
    """Saved where _load_ref_logprobs looks. The fingerprint goes last: it marks the cache as complete."""
    fingerprint_path = adapter_dir / "ref_logprobs_cache.fingerprint"
    fingerprint_path.unlink(missing_ok=True)
    (adapter_dir / "ref_logprobs_cache.json").write_text(json.dumps(ref_logprobs))
    fingerprint_path.write_text(_ref_fingerprint(args, train_examples))

def _train_dpo(model_wrapper, model, tokenizer, train_examples, test_examples,
               adapter_dir, args, base_rate_data, mid_train_concept_vectors=None,
               task_name="dpo_external", resume_path=None):
    """DPO training loop.

    Uses LoRA adapter enable/disable to get policy vs reference log-probs
    without loading two copies of the model.
    """
    import torch.nn.functional as F
    from transformers import get_linear_schedule_with_warmup
    import matplotlib
    matplotlib.use("Agg")   # no display on a rented box
    from matplotlib import pyplot as plt

    dpo_beta = getattr(args, 'dpo_beta', 0.1)
    model_turn_marker = _get_model_turn_marker()
    collate_fn = functools.partial(dpo_collate_fn, tokenizer=tokenizer)

    print(f"Training {model_wrapper.model_name} on DPO with {len(train_examples)} examples, beta={dpo_beta}")

    train_dataset = DPODataset(train_examples, tokenizer, model_turn_marker, args.max_seq_len)

    # Seeded per epoch (below) so a resumed run sees the same batch order and
    # can skip exactly the batches it already trained on.
    loader_gen = torch.Generator()
    train_loader = DataLoader(
        train_dataset, batch_size=args.train_batch_size,
        shuffle=True, collate_fn=collate_fn, num_workers=0, generator=loader_gen,
    )
    val_loader = None
    if test_examples:
        val_loader = DataLoader(
            DPODataset(test_examples, tokenizer, model_turn_marker, args.max_seq_len),
            batch_size=args.train_batch_size, shuffle=False,
            collate_fn=collate_fn, num_workers=0,
        )

    # For dpo_no_ref / contrastive_margin: skip reference logprobs
    no_ref = (task_name in ("dpo_no_ref", "contrastive_margin"))
    use_margin_loss = (task_name == "contrastive_margin")
    margin_value = 1.0

    ref_cache_path = adapter_dir / "ref_logprobs_cache.json"
    ref_fingerprint_path = adapter_dir / "ref_logprobs_cache.fingerprint"
    ref_logprobs_cache = {}

    data_fingerprint = _ref_fingerprint(args, train_examples)
    cache_is_valid = (
        ref_cache_path.exists()
        and ref_fingerprint_path.exists()
        and ref_fingerprint_path.read_text().strip() == data_fingerprint
    )

    if no_ref:
        print(f"\n  No-reference mode: skipping ref logprob computation")
    elif cache_is_valid and not getattr(args, 'overwrite', False):
        with open(ref_cache_path) as f:
            raw = json.load(f)
        ref_logprobs_cache = {int(k): tuple(v) for k, v in raw.items()}
        print(f"\n  Loaded cached reference logprobs ({len(ref_logprobs_cache)} examples)")
    else:
        print(f"\n  Pre-computing reference logprobs for {len(train_examples)} train examples...")
        model.eval()
        model.disable_adapter_layers()   # without the adapter, this is the model before training
        ref_logprobs_cache = compute_ref_logprobs(args, model_wrapper, tokenizer, train_examples)
        model.enable_adapter_layers()
        model.train()
        save_ref_logprobs(args, adapter_dir, train_examples, ref_logprobs_cache)

    # Gradient checkpointing (safe since we don't toggle adapters during training)
    if hasattr(model, 'gradient_checkpointing_enable'):
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable()
        print("  Gradient checkpointing enabled")

    accum = args.gradient_accumulation
    n_batches = len(train_loader)
    # A short last group at the end of an epoch still gets its own optimizer step.
    steps_per_epoch = max(1, math.ceil(n_batches / accum))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = min(50, total_steps // 10)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999))
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps,
    )

    save_every = _every(args.save_every, total_steps)
    eval_every = _every(args.eval_every, total_steps)
    print(f"  {total_steps} optimizer steps ({steps_per_epoch}/epoch), "
          f"checkpoint every {save_every or 'end'}, validation every {eval_every or 'end'}")

    def compute_dpo_loss(batch, batch_indices=None):
        """Returns (loss, chosen_rewards, rejected_rewards); rewards are detached, per example."""
        input_device = model_wrapper._get_input_device()
        chosen_ids = batch["chosen_input_ids"].to(input_device)
        chosen_labels = batch["chosen_labels"].to(input_device)
        chosen_mask = batch["chosen_attention_mask"].to(input_device)
        rejected_ids = batch["rejected_input_ids"].to(input_device)
        rejected_labels = batch["rejected_labels"].to(input_device)
        rejected_mask = batch["rejected_attention_mask"].to(input_device)

        pi_chosen = _compute_dpo_logprobs(model, chosen_ids, chosen_labels, chosen_mask)
        pi_rejected = _compute_dpo_logprobs(model, rejected_ids, rejected_labels, rejected_mask)

        if no_ref:
            ref_chosen = torch.zeros_like(pi_chosen)
            ref_rejected = torch.zeros_like(pi_rejected)
        elif batch_indices is not None:
            ref_chosen = torch.tensor([ref_logprobs_cache[i][0] for i in batch_indices],
                                      device=input_device, dtype=pi_chosen.dtype)
            ref_rejected = torch.tensor([ref_logprobs_cache[i][1] for i in batch_indices],
                                        device=input_device, dtype=pi_rejected.dtype)
        else:
            # Used for validation: reference = the same model with the adapter switched off
            model.disable_adapter_layers()
            with torch.no_grad():
                ref_chosen = _compute_dpo_logprobs(model, chosen_ids, chosen_labels, chosen_mask)
                ref_rejected = _compute_dpo_logprobs(model, rejected_ids, rejected_labels, rejected_mask)
            model.enable_adapter_layers()

        chosen_rewards = dpo_beta * (pi_chosen - ref_chosen)
        rejected_rewards = dpo_beta * (pi_rejected - ref_rejected)

        if use_margin_loss:
            chosen_len = (batch["chosen_labels"][:, 1:].to(input_device) != -100).sum(dim=1).float().clamp(min=1)
            rejected_len = (batch["rejected_labels"][:, 1:].to(input_device) != -100).sum(dim=1).float().clamp(min=1)
            norm_diff = pi_chosen / chosen_len - pi_rejected / rejected_len
            loss = F.relu(margin_value - norm_diff).mean()
        else:
            loss = -F.logsigmoid(chosen_rewards - rejected_rewards).mean()

        return loss, chosen_rewards.detach(), rejected_rewards.detach()

    def evaluate():
        """Mean DPO loss on the test split, or None if there is none."""
        if val_loader is None:
            return None
        model.eval()
        losses = []
        with torch.no_grad():
            for i, batch in enumerate(val_loader):
                if args.max_val_batches and i >= args.max_val_batches:
                    break
                loss, _, _ = compute_dpo_loss(batch, batch_indices=None)
                losses.append(loss.item())
        model.train()
        return sum(losses) / len(losses) if losses else None

    checkpoints_dir = adapter_dir / "checkpoints"
    metrics_path = adapter_dir / "metrics.jsonl"

    global_step = 0
    running_loss_sum = 0.0
    train_loss_history = []
    val_loss_history = []
    best_val_loss = float('inf')
    best_step = 0
    start_epoch = 0
    skip_batches = 0

    if resume_path is not None and (resume_path / "trainer_state.json").exists():
        state = json.loads((resume_path / "trainer_state.json").read_text())
        optimizer.load_state_dict(torch.load(resume_path / "optimizer.pt", map_location="cpu"))
        scheduler.load_state_dict(torch.load(resume_path / "scheduler.pt", map_location="cpu"))
        global_step = state["global_step"]
        running_loss_sum = state["running_loss_sum"]
        train_loss_history = [tuple(x) for x in state["train_loss_history"]]
        val_loss_history = [tuple(x) for x in state["val_loss_history"]]
        best_val_loss = state["best_val_loss"]
        best_step = state["best_step"]
        start_epoch = state["epoch"]
        skip_batches = state["batches_done"]
        if skip_batches >= n_batches:
            start_epoch, skip_batches = start_epoch + 1, 0
        print(f"  Resumed at step {global_step}: epoch {start_epoch + 1}, skipping {skip_batches} batches")
    else:
        if resume_path is not None:
            print(f"  {resume_path} has no trainer_state.json: adapter weights loaded, "
                  f"optimizer and step count start fresh")
        if checkpoints_dir.exists():
            print(f"  Fresh run: removing old checkpoints in {checkpoints_dir}")
            shutil.rmtree(checkpoints_dir)
        metrics_path.write_text("")
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(epoch, batches_done):
        ckpt_dir = checkpoints_dir / f"step_{global_step}"
        ckpt_dir.mkdir(exist_ok=True)
        model.save_pretrained(ckpt_dir)
        torch.save(optimizer.state_dict(), ckpt_dir / "optimizer.pt")
        torch.save(scheduler.state_dict(), ckpt_dir / "scheduler.pt")
        # Written last: a checkpoint without it is incomplete and RESUME=latest skips it.
        (ckpt_dir / "trainer_state.json").write_text(json.dumps({
            "global_step": global_step, "epoch": epoch, "batches_done": batches_done,
            "running_loss_sum": running_loss_sum,
            "train_loss_history": train_loss_history, "val_loss_history": val_loss_history,
            "best_val_loss": best_val_loss, "best_step": best_step,
        }))
        ckpts = sorted((p for p in checkpoints_dir.glob("step_*") if p.is_dir()),
                       key=lambda p: int(p.name.split("_")[1]))
        for old in ckpts[:-max(1, args.max_checkpoints)]:
            shutil.rmtree(old, ignore_errors=True)

    def log_metrics(record):
        with open(metrics_path, "a") as f:
            f.write(json.dumps(record) + "\n")

    def run_validation():
        nonlocal best_val_loss, best_step
        val = evaluate()
        if val is None:
            return None
        val_loss_history.append((global_step, val))
        if val < best_val_loss:
            best_val_loss, best_step = val, global_step
        return val

    model.train()
    last_saved_step = global_step
    for epoch in range(start_epoch, args.epochs):
        loader_gen.manual_seed(args.seed + epoch)
        step_loss = 0.0
        step_chosen, step_rejected = [], []
        for batch_idx, batch in enumerate(tqdm(
            train_loader, desc=f"DPO Epoch {epoch + 1}/{args.epochs}",
        )):
            if epoch == start_epoch and batch_idx < skip_batches:
                continue
            group_start = (batch_idx // accum) * accum
            group_size = min(accum, n_batches - group_start)   # short last group at epoch end

            loss, chosen_r, rejected_r = compute_dpo_loss(batch, batch_indices=batch["example_indices"])
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"Training diverged: the loss is {loss.item()} at step {global_step + 1}. "
                                   f"Try a lower learning rate than {args.lr:g}.")
            (loss / group_size).backward()
            step_loss += loss.item() / group_size
            step_chosen.append(chosen_r.float().cpu())
            step_rejected.append(rejected_r.float().cpu())

            if batch_idx + 1 < group_start + group_size:
                continue

            lr = scheduler.get_last_lr()[0]
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            global_step += 1
            running_loss_sum += step_loss

            margins = torch.cat(step_chosen) - torch.cat(step_rejected)
            record = {
                "step": global_step, "epoch": epoch, "loss": step_loss,
                "avg_loss": running_loss_sum / global_step,
                "reward_margin": margins.mean().item(),
                "reward_acc": (margins > 0).float().mean().item(),
                "lr": lr,
            }
            train_loss_history.append((global_step, step_loss))

            if eval_every and global_step % eval_every == 0:
                record["val_loss"] = run_validation()

            log_metrics(record)
            tqdm.write(
                f"  Step {global_step}/{total_steps}  loss {step_loss:.4f}  "
                f"avg {record['avg_loss']:.4f}  margin {record['reward_margin']:+.4f}  "
                f"acc {record['reward_acc']:.2f}"
                + (f"  val {record['val_loss']:.4f}" if record.get("val_loss") is not None else "")
            )

            if save_every and global_step % save_every == 0:
                save_checkpoint(epoch, batch_idx + 1)
                last_saved_step = global_step

            step_loss = 0.0
            step_chosen, step_rejected = [], []

    if not val_loss_history or val_loss_history[-1][0] != global_step:
        val = run_validation()
        if val is not None:
            log_metrics({"step": global_step, "val_loss": val})
            print(f"  Final validation loss: {val:.4f}")
    if global_step != last_saved_step:
        save_checkpoint(args.epochs - 1, n_batches)

    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    # Save training curves
    fig, ax = plt.subplots(figsize=(10, 6))
    if train_loss_history:
        t_steps, t_losses = zip(*train_loss_history)
        ax.plot(t_steps, t_losses, 'b-o', markersize=3, label='Train DPO Loss')
    if val_loss_history:
        v_steps, v_losses = zip(*val_loss_history)
        ax.plot(v_steps, v_losses, 'r-s', markersize=4, label='Val DPO Loss')
        if best_step > 0:
            ax.axvline(x=best_step, color='green', linestyle='--', alpha=0.7,
                       label=f'Best (step {best_step})')
    ax.set_xlabel('Optimizer Step')
    ax.set_ylabel('DPO Loss')
    ax.set_title(f'{task_name} Training (beta={dpo_beta})')
    ax.legend()
    fig.tight_layout()
    fig.savefig(adapter_dir / "training_curves.png", dpi=150)
    plt.close(fig)

    print(f"\nTraining completed. Adapter for model saved to {adapter_dir}.")
    if train_loss_history:
        k = min(10, max(1, len(train_loss_history) // 2))   # single steps are noisy
        first, last = (sum(l for _, l in part) / k for part in (train_loss_history[:k], train_loss_history[-k:]))
        print(f"  Training loss: {first:.4f} at the start, {last:.4f} at the end (means of {k} steps)"
              + (f". Best validation loss: {best_val_loss:.4f} at step {best_step}" if val_loss_history else ""))


### Main process functions

def prepare_data(args) -> Path:
    """Build (or reuse) the train/test split of DPO pairs; returns the path to data.json.

    An existing data.json is reused when it was built with the same model,
    dataset, n_dpo_examples and seed, so a restarted run keeps the same split and the
    reference-logprob cache stays valid. --overwrite forces a rebuild.
    """
    data_dir = _run_dir(args) / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    data_path = data_dir / "data.json"
    meta = {"model": args.model, "dataset": args.hf_dataset_name, "n_dpo_examples": args.n_dpo_examples, "seed": args.seed}
    if args.skip_multi_turn:   # only then, so that older files still match
        meta["skip_multi_turn"] = True

    print(f"\nPreparing DPO data for {args.model} ({args.n_dpo_examples} examples of {args.hf_dataset_name}, seed={args.seed})")

    if data_path.exists() and not args.overwrite:
        with open(data_path) as f:
            existing = json.load(f)
        if {"dataset": DEFAULT_DATASET, **existing.get("meta", {})} == meta:   # older files name no dataset
            print(f"Loaded existing data: {existing['n_train']} train, {existing['n_test']} test ({data_path})")
            return data_path
        print(f"Existing data.json was built with {existing.get('meta')}, not {meta}: rebuilding")

    # Get BOS token and detect if model is instruct
    from transformers import AutoTokenizer
    base_tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME_MAP.get(args.model, args.model), trust_remote_code=True
    )
    bos_token = getattr(base_tokenizer, 'bos_token', '') or ''
    is_instruct = _detect_model_is_instruct(base_tokenizer)
    print(f"BOS token: {repr(bos_token)}")
    print(f"Model is instruct: {is_instruct}")

    with open(data_dir / "bos_token.txt", 'w') as f:
        f.write(bos_token)

    examples = generate_task_data_dpo_external(
        bos_token=bos_token,
        n_examples=args.n_dpo_examples,
        exclude_type=getattr(args, 'dpo_exclude_type', None),
        dpo_exclude_domains=getattr(args, 'dpo_exclude_domains', None),
        dpo_include_domains=getattr(args, 'dpo_include_domains', None),
        hf_dataset_name=args.hf_dataset_name,
        seed=args.seed,
        skip_multi_turn=args.skip_multi_turn,
    )

    # Train/test split (simple seeded random split for all DPO ablation tasks)
    random.Random(args.seed).shuffle(examples)
    split_point = int(len(examples) * 0.9)
    train_examples = examples[:split_point]
    test_examples = examples[split_point:]

    data = {
        "meta": meta,
        "train": train_examples,
        "test": test_examples,
        "n_train": len(train_examples),
        "n_test": len(test_examples),
    }
    with open(data_path, 'w') as f:
        json.dump(data, f)
    print(f"  Saved: {len(train_examples)} train, {len(test_examples)} test")

    print("\nData preparation complete!")
    return data_path


def _resolve_resume(resume_from, adapter_dir: Path):
    """Turn resume_from (path, checkpoint name or "latest") into a checkpoint dir, or None."""
    if not resume_from:
        return None
    ckpt_root = adapter_dir / "checkpoints"
    if resume_from == "latest":
        ckpts = [p for p in ckpt_root.glob("step_*") if (p / "trainer_state.json").exists()]
        if not ckpts:
            print("RESUME=latest: no complete checkpoint yet, starting fresh")
            return None
        return max(ckpts, key=lambda p: int(p.name.split("_")[1]))
    for cand in (Path(resume_from), ckpt_root / resume_from):
        if (cand / "adapter_config.json").exists():
            return cand
    raise FileNotFoundError(f"resume_from={resume_from!r}: no adapter_config.json there or in {ckpt_root}")


def _save_full_model(model, tokenizer, args, adapter_dir: Path):
    """Merge the trained LoRA adapter into the base weights and save a standalone model.

    The adapter itself stays in adapter_dir too. The full model loads with
    load_model() like any other model, so steering hooks and the probe see plain
    transformer layers rather than a PEFT wrapper.
    """
    out_dir = _full_model_dir(args)
    if args.quantization:
        print(f"  Base model is {args.quantization}-quantized: merging LoRA into quantized "
              f"weights isn't supported, so only the adapter was saved ({adapter_dir})")
        return None

    print(f"\n  Merging the LoRA adapter and saving the full model to {out_dir}")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    merged = model.merge_and_unload()
    merged.config.use_cache = True   # gradient checkpointing turned it off during training
    merged.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)
    # Written last: perform_attribution only loads a folder that has it.
    (out_dir / "finetune_info.json").write_text(json.dumps({
        "base_model": args.model, "base_adapter": args.base_adapter,
        "adapter_dir": str(adapter_dir), "dtype": args.dtype,
        "saved_at": time.time(),   # identifies this run, see _load_measurement_pairs
    }, indent=2))
    return out_dir


def load_finetuned_model(args):
    """Load the full fine-tuned model saved by finetune as a ModelWrapper."""
    
    if args.ref_model:   # already trained, so there is no folder of ours to load
        return load_model(args.model, device=args.device, dtype=args.dtype)

    model_dir = _full_model_dir(args)
    if not (model_dir / "finetune_info.json").exists():
        hint = (" Quantized runs only save the adapter, so they aren't supported here."
                if args.quantization else " Run the train stage first.")
        raise FileNotFoundError(f"No complete fine-tuned model in {model_dir}.{hint}")
    wrapper = load_model(str(model_dir), device=args.device, dtype=args.dtype)
    # Name-based checks elsewhere (e.g. models without a system role) expect the
    # original model name, not the folder path.
    wrapper.model_name = args.model
    print(f"  Loaded fine-tuned model from {model_dir} (model_type={wrapper.model_type})")
    return wrapper
    

def _print_ekfac_size(model, module_names, n_parts) -> None:
    """EK-FAC keeps an [in, in] and an [out, out] float32 matrix per module."""
    # prepare_model wraps each Linear, whose weight is then at <name>.original_module
    modules = [getattr(m, "original_module", m) for m in map(model.get_submodule, module_names)]
    dims = [(m.in_features + (m.bias is not None), m.out_features) for m in modules]
    cov = sum(4 * (i * i + o * o) for i, o in dims) / 1e9
    grad = sum(4 * i * o for i, o in dims) / 1e9
    print(f"  EK-FAC over {len(dims)} modules: about {cov / n_parts:.0f} GB of GPU memory besides the model and "
          f"batch, {2 * cov + grad:.0f} GB of disk")
    if torch.cuda.is_available():
        free = torch.cuda.mem_get_info()[0] / 1e9
        if cov / n_parts > 0.8 * free:
            print(f"  Warning: only {free:.0f} GB of GPU memory is free. Raise --ekfac-partitions or "
                  f"narrow --attribution-layers.")


def _check_single_device(model) -> None:
    devices = {p.device for p in model.parameters()}
    if len(devices) > 1:
        raise RuntimeError(f"The model is spread over {sorted(map(str, devices))}, but kronfluence needs it on one GPU. "
                           f"If it fits on one, set CUDA_VISIBLE_DEVICES=0. Otherwise use "
                           f"--attribution-methods probe, and TrackStar for the gradient-based scores.")


def show_kronfluence_messages() -> None:
    """Print which part kronfluence is on and how long each took. Set here rather than with its
    log_level argument, which would change the level for every library."""
    logger = logging.getLogger("kronfluence")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("  [EK-FAC %(asctime)s] %(message).300s", "%H:%M"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False


def print_scores(method: str, source: str, scores) -> None:
    """One line to see whether a method's scores look sane."""
    ok = sorted(s for s in scores if math.isfinite(s))
    spread = f"lowest {ok[0]:.3g}, median {ok[len(ok) // 2]:.3g}, highest {ok[-1]:.3g}" if ok else "none usable"
    bad = f". WARNING: {len(scores) - len(ok)} are NaN or infinite" if len(ok) < len(scores) else ""
    print(f"  {method} scores of {len(scores)} pairs ({source} queries): {spread}{bad}")


def run_ekfac(args, wrapper, tokenizer, train_dataset, query_datasets, ref_logprobs, cache_id):

    model = wrapper.model
    task = AttributionTask(args, wrapper)
    model = prepare_model(model, task)
    run_dir = _run_dir(args)
    out_dir = run_dir / "attribution"
    n_parts = args.ekfac_partitions
    _print_ekfac_size(model, task.get_influence_tracked_modules(), n_parts)
    if n_parts > 1:   # kronfluence refuses to reuse factors fitted with other arguments
        cache_id = f"{cache_id}_{n_parts}parts"
    if args.ekfac_fit_examples:
        cache_id = f"{cache_id}_fit{args.ekfac_fit_examples}"
    if args.ekfac_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        cache_id = f"{cache_id}_tf32"
    # Do i need to compile??

    # kronfluence reuses saved factors and scores without checking what they were computed
    # from, so each fine-tuning run + query set (cache_id) gets its own folder.
    show_kronfluence_messages()
    analyzer = Analyzer(analysis_name=args.model.replace("/", "_"), model=model, task=task,
                    profile=False, output_dir=str(out_dir / "kronfluence" / cache_id))

    FACTOR_STRATEGY = "ekfac"

    # One collate fn for both train pairs and steered measurement pairs
    dataloader_kwargs = DataLoaderKwargs(collate_fn=functools.partial(
        attribution_collate_fn, tokenizer=tokenizer, ref_logprobs=ref_logprobs))
    analyzer.set_dataloader_kwargs(dataloader_kwargs)

    factors_name = FACTOR_STRATEGY
    factor_args = FactorArguments(strategy=FACTOR_STRATEGY, use_empirical_fisher=True) # use empirical fisher is false by default.
    factor_args.covariance_module_partitions = factor_args.lambda_module_partitions = n_parts

    if args.ekfac_fit_examples:   # the first ones: the training pairs are already shuffled
        factor_args.covariance_max_examples = factor_args.lambda_max_examples = args.ekfac_fit_examples

    USE_HALF_PRECISION = False
    USE_COMPILE = False

    if USE_HALF_PRECISION:
        factor_args = all_low_precision_factor_arguments(strategy=FACTOR_STRATEGY, dtype=torch.bfloat16)
        factors_name += "_half"
    if USE_COMPILE:
        factors_name += "_compile"

    analyzer.fit_all_factors(
        factors_name=factors_name,
        dataset=train_dataset,
        # Not left to kronfluence: it picks one that fits the first few examples, which
        # can be shorter than later ones.
        per_device_batch_size=args.ekfac_batch_size,
        factor_args=factor_args,
        overwrite_output_dir=False,
    )

    score_args = ScoreArguments()
    scores_name = factor_args.strategy

    QUERY_BATCH_SIZE = TRAIN_BATCH_SIZE = args.ekfac_batch_size
    COMPUTE_PER_TOKEN_SCORES = False
    QUERY_GRADIENT_RANK = -1

    if USE_HALF_PRECISION:
        score_args = all_low_precision_score_arguments(dtype=torch.bfloat16)
        scores_name += "_half"
    if USE_COMPILE:
        scores_name += "_compile"
    if COMPUTE_PER_TOKEN_SCORES:
        score_args.compute_per_token_scores = True
        scores_name += "_per_token"
    rank = QUERY_GRADIENT_RANK if QUERY_GRADIENT_RANK != -1 else None
    if rank is not None:
        score_args.query_gradient_low_rank = rank
        score_args.query_gradient_accumulation_steps = 10
        scores_name += f"_qlr{rank}"

    score_args.aggregate_query_gradients = True
    score_args.module_partitions = n_parts

    ekfac_results = {}
    for source, query_dataset in query_datasets.items():
        source_scores_name = f"{scores_name}_rej_{source}"
        analyzer.compute_pairwise_scores(
            scores_name=source_scores_name,
            score_args=score_args,
            factors_name=factors_name,
            query_dataset=query_dataset,
            train_dataset=train_dataset,
            per_device_query_batch_size=QUERY_BATCH_SIZE,
            per_device_train_batch_size=TRAIN_BATCH_SIZE,
            overwrite_output_dir=False,
        )
        row_scores = analyzer.load_pairwise_scores(source_scores_name)["all_modules"]
        ekfac_results[source] = pair_scores(row_scores, len(train_dataset), TRAIN_BATCH_SIZE)   # [1, n_train]
    return ekfac_results

def run_pba(args, wrapper, train_examples, behaviour_datapoints, out_dir, source):
    if not 0 <= args.pba_layer < wrapper.n_layers:
        raise ValueError(f"pba_layer={args.pba_layer} is out of range for a {wrapper.n_layers}-layer model")
    if args.pba_layer == args.injection_layer:
        print(f"  Warning: pba_layer equals injection_layer ({args.pba_layer}); the probe "
              f"will mostly see the injected vector, not the model's response to it")
    attr = run_test_attribution(args, wrapper.model, wrapper.tokenizer, train_examples,
                                behaviour_datapoints, args.pba_layer)
    results = [{"rank": r, "score": s, "index": i, "prompt": ex["prompt"],
                "chosen": ex["chosen"], "rejected": ex["rejected"]}
               for r, (s, i, ex) in enumerate(attr, start=1)]
    (out_dir / f"probe_scores_rej_{source}.json").write_text(json.dumps(
        {"layer": args.pba_layer, "n_behaviour_pairs": len(behaviour_datapoints),
         "results": results}, indent=2))
    print_scores("Probe", source, [r["score"] for r in results])
    return results

def add_lora(model, args):
    from peft import LoraConfig, get_peft_model, TaskType
    return get_peft_model(model, LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=args.lora_rank, lora_alpha=args.lora_alpha,
        target_modules="all-linear", lora_dropout=0.0,
        init_lora_weights=True,
    ))


def finetune(args, data_path: Path):
    """LoRA-finetune the model with DPO on the pairs in data_path."""
    torch.manual_seed(args.seed)   # LoRA initialisation is random
    task_name = "dpo_external"   # _train_dpo's default; as in the original
    adapter_dir = _run_dir(args) / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)


    _ft_tokenizer = _AutoTok.from_pretrained(
        MODEL_NAME_MAP.get(args.model, args.model), trust_remote_code=True
    )
    _detect_model_is_instruct(_ft_tokenizer)

    with open(data_path) as f:
        dataset = json.load(f)

    train_examples = _filter_fitting(dataset["train"], _ft_tokenizer, args.max_seq_len)
    test_examples = _filter_fitting(dataset["test"], _ft_tokenizer, args.max_seq_len)
    n_dropped = dataset["n_train"] + dataset["n_test"] - len(train_examples) - len(test_examples)
    if n_dropped:
        print(f"  Dropped {n_dropped} pairs whose prompt leaves no room for a response "
              f"within max_seq_len={args.max_seq_len}")

    if len(train_examples) == 0:
        raise ValueError(f"No training examples in {data_path}")

    model_wrapper = load_model(args.model, device=args.device, dtype=args.dtype,
                               quantization=args.quantization)
    model = model_wrapper.model
    tokenizer = model_wrapper.tokenizer
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # For full training versions, original repo has an eval introspection function, but we will skip that for now.
    base_adapter = getattr(args, 'base_adapter', None)
    if base_adapter:
        from peft import PeftModel as _PeftModel
        print(f"\n  Merging base adapter: {base_adapter}")
        model = _PeftModel.from_pretrained(model, base_adapter, is_trainable=False)
        model = model.merge_and_unload()
        model_wrapper.model = model

    from peft import PeftModel

    resume_path = _resolve_resume(args.resume_from, adapter_dir)
    if resume_path is not None:
        print(f"Resuming from checkpoint: {resume_path}")
        model = PeftModel.from_pretrained(model, str(resume_path), is_trainable=True)
    else:
        model = add_lora(model, args)
    
    model_wrapper.model = model
    model.print_trainable_parameters()

    base_rate_data = None
    mid_train_concept_vectors = None

    _train_dpo(model_wrapper, model, tokenizer, train_examples, test_examples,
               adapter_dir, args, base_rate_data,
               mid_train_concept_vectors=mid_train_concept_vectors, task_name=task_name,
               resume_path=resume_path)

    _save_full_model(model, tokenizer, args, adapter_dir)

    model_wrapper.cleanup()
    del model, model_wrapper
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\n Finetuning complete!")

def prepare_reference(args, data_path: Path):
    """In place of finetune when args.model is already trained from args.ref_model: save the
    reference log-probs and the info file that the later steps look for."""
    if args.base_adapter or args.quantization:
        raise ValueError("ref_model can't be combined with base_adapter or quantization")
    adapter_dir = _run_dir(args) / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)

    wrapper = load_model(args.ref_model, device=args.device, dtype=args.dtype)
    tokenizer = wrapper.tokenizer
    trained = _AutoTok.from_pretrained(MODEL_NAME_MAP.get(args.model, args.model), trust_remote_code=True)
    if tokenizer.chat_template != trained.chat_template or tokenizer.get_vocab() != trained.get_vocab():
        raise ValueError(f"{args.model} and {args.ref_model} format or tokenize text differently")
    _detect_model_is_instruct(tokenizer)   # sets the turn marker

    train_examples = _filter_fitting(json.loads(data_path.read_text())["train"], tokenizer, args.max_seq_len)
    save_ref_logprobs(args, adapter_dir, train_examples,
                      compute_ref_logprobs(args, wrapper, tokenizer, train_examples))
    wrapper.cleanup()

    info_path = _full_model_dir(args) / "finetune_info.json"
    info_path.parent.mkdir(parents=True, exist_ok=True)
    info_path.write_text(json.dumps({"model": args.model, "ref_model": args.ref_model, "dtype": args.dtype,
                                     "data": _ref_fingerprint(args, train_examples)}))
    
def _measurement_meta(args) -> Dict:
    """The fine-tuning run and settings the measurement pairs depend on."""
    return {
        "finetune": json.loads((_full_model_dir(args) / "finetune_info.json").read_text()),
        **{k: getattr(args, k) for k in ("model", "injection_layer", "strength",
                                         "max_seq_len", "measurement_rejected", "measurement_source",
                                         "min_measurement_pairs", "measurement_strengths")},
        "judge": judge_model(),
    }


def _query_set_id(args, pairs: Dict[str, List[Dict]]) -> str:
    """Short hash of the fine-tuning run, the measurement pairs and the loss settings.

    Scores from two methods are only comparable if they share this ID.
    """
    texts = {src: [[dp[k] for k in ("formatted_prompt", "chosen", "rejected", "concept", "trial", "strength")] for dp in dps]
             for src, dps in pairs.items()}
    return hashlib.sha256(json.dumps(
        [_measurement_meta(args), args.dpo_beta, args.attribution_layers, texts]).encode()).hexdigest()[:12]


def record_score_id(out_dir: Path, method: str, inputs, sources) -> None:
    """Note which query set a method's saved scores belong to (checked by attribution_plots.py).
    One file per method, as methods may run side by side."""
    path = out_dir / "score_ids" / f"{method}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"id": inputs.query_set_id, "queries": inputs.query_kind, "sources": list(sources),
                                "n_queries": {s: len(d) for s, d in inputs.measurement_datapoints.items()}}))


def _load_measurement_pairs(args, wrapper, tokenizer, is_instruct, out_dir: Path):
    """(measurement pairs per rejected source, "model" or "written"), made once and then reused.

    Generation samples at temperature 1 and is sorted by an LLM judge, so every call
    gives different pairs. Saving them lets each attribution method score the same
    query set. They are regenerated if the model or the injection settings changed,
    or with --overwrite.
    """
    pairs_path = out_dir / "measurement_pairs.pt"
    meta = _measurement_meta(args)
    if pairs_path.exists() and not args.overwrite:
        saved = torch.load(pairs_path, map_location="cpu", weights_only=True)
        if saved["meta"] == meta:
            print(f"  Loaded saved measurement pairs from {pairs_path}")
            return saved["pairs"], saved["kind"]
        print("  Saved measurement pairs are from a different model or settings: regenerating")

    if args.measurement_source not in ("auto", "model", "written"):
        raise ValueError(f"measurement_source must be auto, model or written, got {args.measurement_source!r}")
    sources = ["steered", "control"] if args.measurement_rejected == "both" else [args.measurement_rejected]
    kind = "written" if args.measurement_source == "written" else "model"
    tokenizer.padding_side = "left"
    if kind == "model":
        evaluated, pairs = introspective_examples(
            wrapper, args, is_instruct=is_instruct, rejected_source=args.measurement_rejected,
        )
        (out_dir / "measurement_responses.json").write_text(json.dumps(   # to read what the model said
            [{k: v for k, v in r.items() if k not in ("ids", "logprobs")} for r in evaluated], indent=2, default=str))
        if not isinstance(pairs, dict):
            pairs = {args.measurement_rejected: pairs}
        counts = {s: len(pairs[s]) for s in sources}
        if args.measurement_source == "auto" and min(counts.values()) < args.min_measurement_pairs:
            print(f"  Too few pairs from the model's own responses ({counts}, need {args.min_measurement_pairs} each): "
                  f"using written answers as queries instead")
            kind = "written"   # for every source, so that they stay comparable
    if kind == "written":
        pairs = written_examples(wrapper, args, is_instruct, sources)
    tokenizer.padding_side = "right"
    pairs = {s: d for s, d in pairs.items() if d}
    if not pairs:
        raise ValueError("The model gave no introspective/non-introspective pairs to measure. Try another strength or "
                         "injection layer, or measurement_source=auto or written.")
    torch.save({"meta": meta, "kind": kind, "pairs": pairs}, pairs_path)
    print(f"  Query pairs: {', '.join(f'{len(d)} {s}' for s, d in pairs.items())} "
          f"({'written answers' if kind == 'written' else 'own responses of the model'})")
    return pairs, kind


def load_attribution_inputs(args) -> SimpleNamespace:
    """Everything an attribution method needs: the fine-tuned model, the training pairs
    with their reference log-probs, and the measurement pairs."""
    resolve_layers(args)
    run_dir = _run_dir(args)
    out_dir = run_dir / "attribution"
    out_dir.mkdir(parents=True, exist_ok=True)
    data_path = run_dir / "data" / "data.json"

    wrapper = load_finetuned_model(args)
    # The same results, but "eager" keeps every attention map for the backward pass: twice the memory on long pairs
    wrapper.model.set_attn_implementation("sdpa")
    tokenizer = wrapper.tokenizer
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"   # as in training
    is_instruct = _detect_model_is_instruct(tokenizer)   # sets the turn marker used to mask prompt labels

    # The same pairs, in the same order, as finetune trained on
    train_examples = _filter_fitting(json.loads(data_path.read_text())["train"], tokenizer, args.max_seq_len)
    ref_logprobs = _load_ref_logprobs(args, run_dir / "adapter", train_examples)
    train_dataset = DPODataset(train_examples, tokenizer, _get_model_turn_marker(), args.max_seq_len)
    measurement_datapoints, query_kind = _load_measurement_pairs(args, wrapper, tokenizer, is_instruct, out_dir)

    return SimpleNamespace(
        out_dir=out_dir, wrapper=wrapper, tokenizer=tokenizer, train_examples=train_examples,
        train_dataset=train_dataset, ref_logprobs=ref_logprobs,
        measurement_datapoints=measurement_datapoints,
        query_set_id=_query_set_id(args, measurement_datapoints), query_kind=query_kind,
    )


def build_query_datasets(args, inputs) -> Dict[str, List[Dict]]:
    """Tokenized measurement pairs with unsteered reference log-probs, per rejected source.
    Set measurement_strengths to have them cover several injection strengths."""
    return {src: attribution_examples(
                inputs.wrapper, dps,
                DPODataset(dps, inputs.tokenizer, _get_model_turn_marker(), args.max_seq_len))
            for src, dps in inputs.measurement_datapoints.items()}


def ekfac_share(args, n_layers: int) -> SimpleNamespace:
    """args for the layers and partitions of args.ekfac_shard ("i/n")."""
    i, n = (int(x) for x in args.ekfac_shard.split("/"))
    layers = _parse_layers(args.attribution_layers, n_layers)
    if not 1 <= i <= n <= len(layers):
        raise ValueError(f"ekfac_shard={args.ekfac_shard!r}: need i/n with 1 <= i <= n <= {len(layers)}, the number of layers")
    share = layers[(i - 1) * len(layers) // n:i * len(layers) // n]
    return SimpleNamespace(**{**vars(args), "attribution_layers": f"{share[0]}-{share[-1]}",
                              "ekfac_partitions": math.ceil(args.ekfac_partitions * len(share) / len(layers))})


def merge_ekfac_shares(args, inputs, scores: Dict[str, torch.Tensor]):
    """Save this share's scores. Returns the sum over all shares, or None if some aren't done yet.

    EK-FAC treats every module separately, so a pair's score is a sum over the modules and
    the shares can be computed apart. The last one to finish finds the others' files.
    """
    i, n = (int(x) for x in args.ekfac_shard.split("/"))
    folder = inputs.out_dir / "ekfac_shares"
    folder.mkdir(exist_ok=True)
    # The query set ID covers the model, the data, the queries and attribution_layers
    settings = {"id": inputs.query_set_id, "shares": n, "fit_examples": args.ekfac_fit_examples, "tf32": args.ekfac_tf32}
    path = folder / f"{i}of{n}.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"settings": settings, "scores": {s: v[0].tolist() for s, v in scores.items()}}))
    temporary.replace(path)   # in one go: another share may be reading it

    total, missing = None, []
    for j in range(1, n + 1):
        file = folder / f"{j}of{n}.json"
        share = json.loads(file.read_text()) if file.exists() else {}
        if share.get("settings") != settings:
            missing.append(f"{j}/{n}")
            continue
        found = {s: torch.tensor([v], dtype=torch.float64) for s, v in share["scores"].items()}
        total = {s: total[s] + v for s, v in found.items()} if total else found
    if missing:
        print(f"  EK-FAC share {i}/{n} is done. Still needed: {', '.join(missing)}")
        return None
    print(f"  All {n} EK-FAC shares are done: added up")
    return total


def run_attributions(args, ekfac = None, pba = None):
    """ekfac and pba default to whether args.attribution_methods names them."""
    methods = {m.strip() for m in args.attribution_methods.split(",")}
    if not methods <= {"probe", "ekfac"}:
        raise ValueError(f"attribution_methods: expected probe and/or ekfac, got {args.attribution_methods!r}")
    ekfac = "ekfac" in methods if ekfac is None else ekfac
    pba = "probe" in methods if pba is None else pba

    inputs = load_attribution_inputs(args)
    out_dir, wrapper = inputs.out_dir, inputs.wrapper
    if ekfac:
        _check_single_device(wrapper.model)   # now rather than after the probe

    results = {}
    if pba:   # before prepare_model touches the modules
        results["pba"] = {src: run_pba(args, wrapper, inputs.train_examples, dps, out_dir, src)
                          for src, dps in inputs.measurement_datapoints.items()}
        record_score_id(out_dir, "probe", inputs, results["pba"])
    if ekfac:
        query_datasets = build_query_datasets(args, inputs)
        wrapper.model.eval()
        ek_args, cache_id = args, inputs.query_set_id
        if args.ekfac_shard:
            ek_args = ekfac_share(args, wrapper.n_layers)
            cache_id = f"{cache_id}_layers{ek_args.attribution_layers}"
            print(f"  EK-FAC share {args.ekfac_shard}: layers {ek_args.attribution_layers}")
        ek = run_ekfac(ek_args, wrapper, inputs.tokenizer, inputs.train_dataset, query_datasets, inputs.ref_logprobs, cache_id)
        if args.ekfac_shard:
            ek = merge_ekfac_shares(args, inputs, ek)
        if ek:
            path = out_dir / "ekfac_scores.json"
            temporary = path.with_suffix(f".{os.getpid()}.tmp")   # two shares may finish, and write this, at the same time
            temporary.write_text(json.dumps({s: v[0].tolist() for s, v in ek.items()}))
            temporary.replace(path)
            record_score_id(out_dir, "ekfac", inputs, ek)
            for src, v in ek.items():
                print_scores("EK-FAC", src, v[0].tolist())
            results["ekfac"] = ek
    wrapper.cleanup()
    return results

### Main function

def run_experiment(args):
    """Run the pipeline stages chosen by args.stage: data -> train -> attribution."""
    if args.stage not in ("all", "data", "train", "queries", "attribution", "ekfac"):
        raise ValueError(f"stage must be all, data, train, queries, attribution or ekfac, got {args.stage!r}")
    resolve_layers(args)
    run_dir = _run_dir(args)
    run_dir.mkdir(parents=True, exist_ok=True)
    config = vars(args)
    print("Config:\n" + "\n".join(f"  {k} = {v!r}" for k, v in config.items()))
    print(f"  output: {run_dir}")
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    if args.stage in ("all", "data", "train"):
        data_path = prepare_data(args)
    if args.stage in ("all", "train"):
        if args.ref_model:
            prepare_reference(args, data_path)
        else:
            finetune(args, data_path)
    if args.stage == "queries":   # so that EK-FAC and TrackStar can then run side by side
        load_attribution_inputs(args).wrapper.cleanup()
    if args.stage in ("all", "attribution"):
        run_attributions(args)
    if args.stage == "ekfac":
        run_attributions(args, ekfac=True, pba=False)


if __name__ == "__main__":
    run_experiment(_build_args())
