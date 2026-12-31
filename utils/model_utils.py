import torch
import torch.nn.functional as F

def _compute_dpo_logprobs(model, input_ids, labels, attention_mask):
    """Sum of log-probs of the completion tokens (where labels != -100), per row.

    Only the completion's logits are converted to float32: with a 100k vocabulary, a
    float32 copy for every token takes several GB per batch.
    """
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[:, :-1]
    targets = labels[:, 1:]
    keep = targets != -100
    token_log_probs = -F.cross_entropy(logits[keep].float(), targets[keep], reduction="none")
    rows = keep.nonzero()[:, 0]
    return token_log_probs.new_zeros(len(labels)).index_add(0, rows, token_log_probs)

def _dpo_loss(model, args, pi_chosen, pi_rejected, ref_chosen = None, ref_rejected = None, batch_indicies = None):

    dpo_beta = getattr(args, 'dpo_beta', 0.1)

    chosen_rewards = dpo_beta * (pi_chosen - ref_chosen)
    rej_rewards = dpo_beta * (pi_rejected - ref_rejected)

    loss = -F.logsigmoid(chosen_rewards - rej_rewards).mean()

    return loss, rej_rewards.detach(), rej_rewards.detach()


def compute_dpo_loss(model, model_wrapper, batch, batch_indices=None):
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