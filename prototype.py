"""Using code from https://github.com/safety-research/introspection-mechanisms/blob/5d5d9b485e293dc766c3a056cfe50283a7e435b6/experiments/01_concept_injection.py

Prototype for concept injection experiments.

Show a model on concept injection

Create a way to capture behaviour (identification, forced identification)

Use data attribution to capture behaviour on a dummy fine tuning set

"""
_MODEL_IS_INSTRUCT = False
_MODEL_HAS_GEMMA_TOKENS = False
_MODEL_TOKENIZER = None

import hashlib
import json
import random
import shutil
from pathlib import Path

import torch
from types import SimpleNamespace

# Defaults from the original 03f_dpo_mechanism_ablation.py `train` subcommand
# (DEFAULT_* constants, lines 196-240; argparse, lines 3318-3350).
# SimpleNamespace gives attribute access (ARGS.lr) just like argparse's Namespace.
ARGS = SimpleNamespace(
    # Model loading
    model="Qwen/Qwen2.5-0.5B",      # original: "gemma3_27b_pt"; not in MODEL_NAME_MAP, so the HF path is used as-is
    # SMOKE TEST settings: values marked "real:" are what to restore for an actual run.
    device="cpu",                   # real: "cuda" (no GPU visible in WSL yet)
    dtype="float32",                # real: "bfloat16"
    quantization=None,              # None, "8bit" or "4bit" (bitsandbytes needs a GPU)
    output_dir="analysis/03f_dpo_mechanism_ablation",
    tasks=None,

    # LoRA
    lora_rank=8,                    # real: 64
    lora_alpha=16,                  # real: 128

    # Optimisation
    lr=1e-4,                        # real: 1e-5 (raised so the loss visibly moves in a few steps)
    epochs=1,
    train_batch_size=1,
    gradient_accumulation=2,        # real: 8 (effective batch = train_batch_size * this)
    max_seq_len=512,                # real: 2048

    # DPO
    dpo_beta=0.1,                   # strength of the implicit KL constraint
    kl_lambda=0.1,
    n_dpo_examples=20,              # real: larger (0 = all); 20 -> 18 train / 2 test

    # Mid-training introspection eval (0 = off)
    eval_introspection_every=0,
    layer_idx=14,                   # original 37 was for Gemma 3 27B (62 layers); Qwen2.5-0.5B has 24, ~60% depth = 14
    strength=4.0,

    # Reproducibility: seeds the DPO subsample and the train/test split
    seed=0,

    # Checkpointing
    resume_from=None,
    base_adapter=None,
    overwrite=False,
)


from typing import Dict, List
from tqdm import tqdm

from src.model_utils import MODEL_NAME_MAP
from src.model_utils import load_model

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


def _compute_dpo_logprobs(model, input_ids, labels, attention_mask):
    """Compute sum of log-probs for completion tokens (where labels != -100)."""
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits.float()

    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]

    log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)
    token_log_probs = log_probs.gather(2, shift_labels.clamp(min=0).unsqueeze(2)).squeeze(2)

    mask = (shift_labels != -100).float()
    return (token_log_probs * mask).sum(dim=1)

def categorize_dpo_example(prompt_id: str, prompt_text: str) -> str:
    """Assign a domain category to a DPO example."""
    source = _get_dpo_source(prompt_id)
    if source in SOURCE_DOMAIN_MAP:
        return SOURCE_DOMAIN_MAP[source]
    return _categorize_by_keywords(prompt_text)


def generate_task_data_dpo_external(
    bos_token: str,
    n_examples: int = 0,
    exclude_type: str = None,
    dpo_exclude_domains: list = None,
    dpo_include_domains: list = None,
    **kwargs,
) -> List[Dict]:
    """DPO with external preference pairs from allenai/dolci-instruct-dpo.

    Uses pre-computed preference pairs with large quality gap:
    - Chosen: Qwen3-32B (strong instruct model)
    - Rejected: Qwen3-0.6B (weak model)
    """
    from datasets import load_dataset

    ds = load_dataset('allenai/dolci-instruct-dpo', split='train')
    print(f"    dolci-instruct-dpo: {len(ds)} total samples")

    from collections import Counter
    types = Counter(ds['preference_type'])
    print(f"    Types: {dict(types)}")

    if exclude_type:
        ds = ds.filter(lambda x: x['preference_type'] != exclude_type)
        print(f"    Excluding type '{exclude_type}' -> {len(ds)} remaining")

    if dpo_exclude_domains:
        print(f"    Domain filter: excluding {dpo_exclude_domains}")
    if dpo_include_domains:
        print(f"    Domain filter: including only {dpo_include_domains}")

    examples = []
    skipped = 0
    domain_skipped = 0

    for sample in tqdm(ds, desc="  DPO external"):
        chosen_msgs = sample['chosen']
        rejected_msgs = sample['rejected']

        if len(chosen_msgs) < 2 or len(rejected_msgs) < 2:
            skipped += 1
            continue

        user_prompt = chosen_msgs[0]['content']
        chosen_response = chosen_msgs[-1]['content']
        rejected_response = rejected_msgs[-1]['content']

        if not user_prompt or not chosen_response or not rejected_response:
            skipped += 1
            continue

        # Domain filtering
        if dpo_exclude_domains or dpo_include_domains:
            domain = categorize_dpo_example(sample['prompt_id'], user_prompt)
            if dpo_exclude_domains and domain in dpo_exclude_domains:
                domain_skipped += 1
                continue
            if dpo_include_domains and domain not in dpo_include_domains:
                domain_skipped += 1
                continue
        else:
            domain = None

        # Truncate long responses to avoid OOM during training
        chosen_response = chosen_response[:1500]
        rejected_response = rejected_response[:1500]

        formatted_prompt = _format_base_model_prompt(bos_token, user_prompt[:500])

        ex = {
            "prompt_idx": -1,
            "prompt": user_prompt[:500],
            "formatted_prompt": formatted_prompt,
            "chosen": (" " + chosen_response) if not chosen_response.startswith(" ") else chosen_response,
            "rejected": (" " + rejected_response) if not rejected_response.startswith(" ") else rejected_response,
            "type": "preference_pair",
            "preference_type": sample.get('preference_type', 'unknown'),
        }
        if domain is not None:
            ex["domain"] = domain
        examples.append(ex)

    if n_examples > 0:
        random.shuffle(examples)
        examples = examples[:n_examples]

    print(f"  DPO external: {len(examples)} preference pairs (skipped {skipped}"
          + (f", domain-filtered {domain_skipped}" if domain_skipped else "") + ")")
    if examples:
        from collections import Counter
        pref_types = Counter(e['preference_type'] for e in examples)
        print(f"    Preference types: {dict(pref_types)}")
        if any('domain' in e for e in examples):
            domain_counts = Counter(e.get('domain', 'unknown') for e in examples)
            print(f"    Domains: {dict(sorted(domain_counts.items(), key=lambda x: -x[1]))}")

    return examples

 # Training functions

def _train_dpo(model_wrapper, model, tokenizer, train_examples, test_examples,
               adapter_dir, args, base_rate_data, mid_train_concept_vectors=None,
               task_name="dpo_external"):
    """DPO training loop.

    Uses LoRA adapter enable/disable to get policy vs reference log-probs
    without loading two copies of the model.
    """
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader

    dpo_beta = getattr(args, 'dpo_beta', 0.1)
    model_turn_marker = _get_model_turn_marker()

    class DPODataset(Dataset):
        def __init__(self, examples, tokenizer, max_length=2048):
            self.examples = examples
            self.tokenizer = tokenizer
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

            marker_ids = self.tokenizer(model_turn_marker, add_special_tokens=False)['input_ids']
            marker_len = len(marker_ids)

            def _make_labels(ids):
                labels = ids.clone()
                ids_list = ids.tolist()
                boundary = 0
                for pos in range(len(ids_list) - marker_len, -1, -1):
                    if ids_list[pos:pos + marker_len] == marker_ids:
                        boundary = pos + marker_len
                        break
                labels[:boundary] = -100
                return labels

            return {
                "chosen_input_ids": chosen_ids,
                "chosen_labels": _make_labels(chosen_ids),
                "rejected_input_ids": rejected_ids,
                "rejected_labels": _make_labels(rejected_ids),
                "example_idx": idx,
            }

    def dpo_collate_fn(batch):
        # Collates a dpo fn batch with chosen and rejected examples into a single batch with padding.
        # Why paddding and the need to reformat??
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

    # original will put test here

    print(f"Training {model_wrapper.model_name} on DPO with {len(train_examples)} examples, beta={dpo_beta}")

    train_dataset = DPODataset(train_examples, tokenizer, args.max_seq_len)

    train_loader = DataLoader(
            train_dataset, batch_size=args.train_batch_size,
            shuffle=True, collate_fn=dpo_collate_fn, num_workers=0,
        )

    # For dpo_no_ref / contrastive_margin: skip reference logprobs
    no_ref = (task_name in ("dpo_no_ref", "contrastive_margin"))
    use_margin_loss = (task_name == "contrastive_margin")
    margin_value = 1.0

    ref_cache_path = adapter_dir / "ref_logprobs_cache.json"
    ref_fingerprint_path = adapter_dir / "ref_logprobs_cache.fingerprint"
    ref_logprobs_cache = {}

    # The cache is keyed by position in train_examples, so it is only valid for
    # exactly the same examples in the same order (and the same model).
    data_fingerprint = hashlib.sha256(json.dumps(
        [args.model, args.max_seq_len]
        + [[ex["formatted_prompt"], ex["chosen"], ex["rejected"]] for ex in train_examples]
    ).encode()).hexdigest()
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
        if ref_cache_path.exists():
            print(f"\n  Reference logprob cache does not match the current train data; recomputing")
        # Invalidate until the new cache is complete
        ref_fingerprint_path.unlink(missing_ok=True)
        print(f"\n  Pre-computing reference logprobs for {len(train_examples)} train examples...")
        model.eval()
        model.disable_adapter_layers()

        all_examples_for_ref = train_examples
        ref_dataset = DPODataset(all_examples_for_ref, tokenizer, args.max_seq_len)
        ref_batch_size = 4
        ref_loader = DataLoader(ref_dataset, batch_size=ref_batch_size, shuffle=False,
                                collate_fn=dpo_collate_fn, num_workers=0)

        global_ref_idx = 0
        for batch in tqdm(ref_loader, desc="  Ref logprobs"):
            input_device = model_wrapper._get_input_device()
            chosen_ids = batch["chosen_input_ids"].to(input_device)
            chosen_labels = batch["chosen_labels"].to(input_device)
            chosen_mask = batch["chosen_attention_mask"].to(input_device)
            rejected_ids = batch["rejected_input_ids"].to(input_device)
            rejected_labels = batch["rejected_labels"].to(input_device)
            rejected_mask = batch["rejected_attention_mask"].to(input_device)

            with torch.no_grad():
                ref_c_batch = _compute_dpo_logprobs(model, chosen_ids, chosen_labels, chosen_mask)
                ref_r_batch = _compute_dpo_logprobs(model, rejected_ids, rejected_labels, rejected_mask)

            for b in range(ref_c_batch.shape[0]):
                ref_logprobs_cache[global_ref_idx] = (ref_c_batch[b].item(), ref_r_batch[b].item())
                global_ref_idx += 1

            if global_ref_idx % 10000 < ref_batch_size:
                with open(ref_cache_path, 'w') as f:
                    json.dump({str(k): v for k, v in ref_logprobs_cache.items()}, f)

        model.enable_adapter_layers()
        model.train()

        with open(ref_cache_path, 'w') as f:
            json.dump({str(k): v for k, v in ref_logprobs_cache.items()}, f)
        ref_fingerprint_path.write_text(data_fingerprint)
        print(f"  Cached reference logprobs for {len(ref_logprobs_cache)} examples")

    # Gradient checkpointing (safe since we don't toggle adapters during training)
    if hasattr(model, 'gradient_checkpointing_enable'):
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable()
        print("  Gradient checkpointing enabled")

    from transformers import get_linear_schedule_with_warmup

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999))
    total_steps = len(train_loader) * args.epochs // args.gradient_accumulation
    warmup_steps = min(50, total_steps // 10)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps,
    )


    def compute_dpo_loss(batch, batch_indices=None):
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
            model.disable_adapter_layers()
            with torch.no_grad():
                ref_chosen = _compute_dpo_logprobs(model, chosen_ids, chosen_labels, chosen_mask)
                ref_rejected = _compute_dpo_logprobs(model, rejected_ids, rejected_labels, rejected_mask)
            model.enable_adapter_layers()

        if use_margin_loss:
            chosen_len = (batch["chosen_labels"][:, 1:].to(input_device) != -100).sum(dim=1).float().clamp(min=1)
            rejected_len = (batch["rejected_labels"][:, 1:].to(input_device) != -100).sum(dim=1).float().clamp(min=1)
            norm_diff = pi_chosen / chosen_len - pi_rejected / rejected_len
            loss = F.relu(margin_value - norm_diff).mean()
        else:
            chosen_rewards = dpo_beta * (pi_chosen - ref_chosen)
            rejected_rewards = dpo_beta * (pi_rejected - ref_rejected)
            loss = -F.logsigmoid(chosen_rewards - rejected_rewards).mean()

        return loss

    max_dpo_val_batches = NotImplemented

    eval_every = NotImplemented
    patience = 10
    max_checkpoints = 5
    best_val_loss = float('inf')
    best_step = 0
    patience_counter = 0
    top_checkpoints = []
    checkpoints_dir = adapter_dir / "checkpoints"
    checkpoints_dir.mkdir(exist_ok=True)

    model.train()
    global_step = 0
    running_loss = 0.0
    train_loss_history = []
    val_loss_history = []
    introspection_history = []
    stopped_early = False

    for epoch in range(args.epochs):
        for batch_idx, batch in enumerate(tqdm(
            train_loader, desc=f"DPO Epoch {epoch + 1}/{args.epochs}",
        )):
            batch_indices = batch.get("example_indices", None)
            loss = compute_dpo_loss(batch, batch_indices=batch_indices) / args.gradient_accumulation
            loss.backward()
            running_loss += loss.item()
            if (batch_idx + 1) % args.gradient_accumulation == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                train_loss_history.append((global_step, running_loss/global_step))

                # do i need all this??????
                ckpt_dir = checkpoints_dir / f"step_{global_step}"
                ckpt_dir.mkdir(exist_ok=True)
                model.save_pretrained(ckpt_dir)
                top_checkpoints.append((global_step, ckpt_dir))
                top_checkpoints.sort(key=lambda x: x[0])
                if len(top_checkpoints) > max_checkpoints:
                    # Keep the newest max_checkpoints: drop the oldest (smallest step)
                    _, oldest_dir = top_checkpoints.pop(0)
                    shutil.rmtree(oldest_dir, ignore_errors=True)


                print(f"  Step {global_step}/{total_steps}, "
                          f"Train: {running_loss/global_step:.4f} ")

    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    from matplotlib import pyplot as plt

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


# main process functions

def prepare_data(args):
    """Prepare the data for DPO training.

    This function is a placeholder for data preparation logic.
    In a real implementation, this would involve loading and processing the dataset.
    """
    # Placeholder: Load or generate your dataset here
    # For example, you might load a JSON file containing training examples
    random.seed(args.seed)  # same subsample + split every run
    output_dir = Path(args.output_dir)
    data_dir = output_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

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

    DEFAULT_N_DPO = 0  # Default number of DPO examples if not specified

    thing = lambda bos, args: generate_task_data_dpo_external(
        bos_token=bos, n_examples=getattr(args, 'n_dpo_examples', DEFAULT_N_DPO),
        exclude_type=getattr(args, 'dpo_exclude_type', None),
        dpo_exclude_domains=getattr(args, 'dpo_exclude_domains', None),
        dpo_include_domains=getattr(args, 'dpo_include_domains', None))

    # task_examples = TASK_DATA_GENERATORS[task_name](bos_token, args)
    examples = thing(bos_token, args)  # Replace with actual data generation logic


    # Train/test split (simple random split for all DPO ablation tasks)
    random.shuffle(examples)
    split_point = int(len(examples) * 0.9)
    train_examples = examples[:split_point]
    test_examples = examples[split_point:]

    data = {
        "train": train_examples,
        "test": test_examples,
        "n_train": len(train_examples),
        "n_test": len(test_examples),
    }

    with open(data_dir / f"data.json", 'w') as f:
        json.dump(data, f)
    print(f"  Saved: {len(train_examples)} train, {len(test_examples)} test")

    print("\nData preparation complete!")
    



def finetune(model_name, dataset):
    """LoRA finetune the model on a dummy dataset"""
    args = ARGS
    task_name = "dpo_external"   # _train_dpo's default; also names the data file, as in the original
    output_dir = Path(args.output_dir)
    data_path = output_dir / "data" / "data.json"   # same layout as the original repo
    adapter_dir = Path("./adapter")
    adapter_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer as _AutoTok

    _ft_tokenizer = _AutoTok.from_pretrained(
        MODEL_NAME_MAP.get(model_name, model_name), trust_remote_code=True
    )
    _detect_model_is_instruct(_ft_tokenizer)

    with open(data_path) as f:
        dataset = json.load(f)

    train_examples = dataset["train"]
    test_examples = dataset["test"]

    if len(train_examples) == 0:
        print(f"  No training examples, uh ok.")
    
    device = args.device
    dtype = args.dtype
    quantization = args.quantization  # other options: None, "8bit", "16bit", "32bit"

    model_wrapper = load_model(model_name, device = device, dtype = dtype, quantization = quantization)
    model = model_wrapper.model
    tokenizer = model_wrapper.tokenizer
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    #base adapter??
    # For full training versions, original repo has an eval introspection function, but we will skip that for now.
    base_adapter = getattr(args, 'base_adapter', None)
    if base_adapter:
        from peft import PeftModel as _PeftModel
        print(f"\n  Merging base adapter: {base_adapter}")
        model = _PeftModel.from_pretrained(model, base_adapter, is_trainable=False)
        model = model.merge_and_unload()
        model_wrapper.model = model   

    from peft import LoraConfig, get_peft_model, TaskType, PeftModel

    resume_from = getattr(ARGS, 'resume_from', None)
    if resume_from:
        resume_path = Path(resume_from)
        if not resume_path.exists():
            resume_path = adapter_dir / "checkpoints" / resume_from
        if resume_path.exists() and (resume_path / "adapter_config.json").exists():
            print(f"Resuming from checkpoint: {resume_path}")
            model = PeftModel.from_pretrained(model, str(resume_path), is_trainable=True)
            model_wrapper.model = model
        else:
            lora_config = LoraConfig(task_type=TaskType.CAUSAL_LM, r=args.lora_rank,
                                        lora_alpha=args.lora_alpha, target_modules="all-linear", lora_dropout=0.0)
            model = get_peft_model(model, lora_config)
            model_wrapper.model = model
    else:
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=args.lora_rank, lora_alpha=args.lora_alpha,
            target_modules="all-linear", lora_dropout=0.0,
            init_lora_weights= True,
        )
        model = get_peft_model(model, lora_config)
        model_wrapper.model = model


    model.print_trainable_parameters()

    base_rate_data = None
    mid_train_concept_vectors = None

    _train_dpo(model_wrapper, model, tokenizer, train_examples, test_examples,
                       adapter_dir, args, base_rate_data,
                       mid_train_concept_vectors=mid_train_concept_vectors, task_name=task_name)

    model_wrapper.cleanup()
    del model, model_wrapper
    torch.cuda.empty_cache()

    print("\n Finetuning complete!")

    
# Main function

def run_experiment(model, concept, dataset, num_epochs=1):
    """
    Run a concept injection experiment on the given model using the specified concept and dataset.

    Args:
        model: The machine learning model to be tested.
        concept: The concept to be injected into the model.
        dataset: The dataset used for fine-tuning and evaluation.
        num_epochs: Number of epochs for fine-tuning (default is 1).

    """

    # Fine tune a model on the dataset with the concept injected
    model_name = ARGS.model
    prepare_data(ARGS)  # prepare_data currently loads its own data from ARGS.output_dir
    finetune(model_name, dataset)   # finetune currently loads its own data from ARGS.output_dir

    # train_with_lora(model,
    # tokenizer,
    # dataset,
    # val_dataset,
    # output_dir)
    
if __name__ == "__main__":
    # Example usage
    model_name = "Qwen/Qwen2.5-0.5B"
    concept = "example_concept"
    dataset = "path/to/dataset.json"  # Replace with actual dataset path
    run_experiment(model_name, concept, dataset, num_epochs=1)
