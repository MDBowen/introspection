import torch
import torch.nn.functional as F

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