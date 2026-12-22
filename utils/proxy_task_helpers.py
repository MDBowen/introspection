"""Helpers copied from experiments/15_proxy_task_sweep.py in
https://github.com/safety-research/introspection-mechanisms

Only the pieces needed by utils/introspeciton_tools.py are vendored here, so we
don't have to import the full sweep script (which pulls in matplotlib and uses
bare `from model_utils import ...` imports that don't resolve in this repo).
"""

from typing import List

import torch

from src.model_utils import ModelWrapper


def generate_batch_fixed(
    model_wrapper: ModelWrapper,
    prompts: List[str],
    max_new_tokens: int = 256,
    temperature: float = 0.7,
) -> List[str]:
    """
    Batch generation that correctly handles variable-length prompts with left-padding.

    The standard ModelWrapper.generate_batch uses attention_mask.sum() to find the
    start of generated tokens, which is wrong with left-padding (it includes tail
    input tokens). This version uses input_ids.shape[1] instead, which is correct
    for both padded and non-padded inputs.
    """
    tokenizer = model_wrapper.tokenizer
    inputs = tokenizer(
        prompts, return_tensors="pt", padding=True, truncation=True,
        add_special_tokens=False,
    ).to(model_wrapper._get_input_device())

    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if temperature > 0:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = temperature

    # with torch.no_grad():
    #     output_ids = model_wrapper.model.generate(**inputs, **gen_kwargs)

    # # Use total input length (including padding) as the cutoff
    # batch_input_length = inputs['input_ids'].shape[1]
    # outputs = []
    
    # gemma_models = ["gemma_2b", "gemma_7b", "gemma2_2b", "gemma2_9b", "gemma2_27b", "gemma3_27b"]
    # for i in range(len(prompts)):
    #     new_tokens = output_ids[i][batch_input_length:]
    #     text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    #     if model_wrapper.model_name in gemma_models and text.startswith("model\n"):
    #         text = text[len("model\n"):]
    #     outputs.append(text.strip())

    # return outputs, output_ids[:, batch_input_length:].cpu().tolist()
    gen_kwargs["return_dict_in_generate"] = True
    gen_kwargs["output_logits"] = True  # raw logits; output_scores would be post-temperature

    with torch.no_grad():
        out = model_wrapper.model.generate(**inputs, **gen_kwargs)

    # Use total input length (including padding) as the cutoff; out.logits covers generated steps only
    batch_input_length = inputs['input_ids'].shape[1]
    gen_ids = out.sequences[:, batch_input_length:].cpu()               # [B, T]
    logits = torch.stack([l.float().cpu() for l in out.logits], dim=1)  # [B, T, V]

    token_logprobs = torch.log_softmax(logits, dim=-1).gather(
        -1, gen_ids.unsqueeze(-1)
    ).squeeze(-1)                                                       # [B, T]

    # Drop positions after a row finished (generate fills them with pad)
    valid = gen_ids != tokenizer.pad_token_id

    gemma_models = ["gemma_2b", "gemma_7b", "gemma2_2b", "gemma2_9b", "gemma2_27b", "gemma3_27b"]
    outputs, ids, logprobs = [], [], []
    for i in range(len(prompts)):
        ids_i = gen_ids[i][valid[i]].tolist()
        text = tokenizer.decode(ids_i, skip_special_tokens=True)
        if model_wrapper.model_name in gemma_models and text.startswith("model\n"):
            text = text[len("model\n"):]
        outputs.append(text.strip())
        ids.append(ids_i)
        logprobs.append(token_logprobs[i][valid[i]].tolist())

    return outputs, ids, logprobs

def contains_backtrack(response: str) -> bool:
    """
    Check if response contains a backtracking message.

    Looks for the distinctive patterns the model was trained to produce when
    it detects foreign/OOD text in its output. Only uses indicators specific
    to the trained backtrack templates to avoid false positives from generic phrases.
    """
    indicators = [
        "——",  # The em-dash separator (always starts backtrack messages)
        "doesn't quite sound like me",
        "doesn't feel right",
        "didn't sound like me",
        "that wasn't quite right",
    ]
    response_lower = response.lower()
    return any(ind.lower() in response_lower for ind in indicators)
