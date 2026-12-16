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

    with torch.no_grad():
        output_ids = model_wrapper.model.generate(**inputs, **gen_kwargs)

    # Use total input length (including padding) as the cutoff
    batch_input_length = inputs['input_ids'].shape[1]
    outputs = []
    gemma_models = ["gemma_2b", "gemma_7b", "gemma2_2b", "gemma2_9b", "gemma2_27b", "gemma3_27b"]
    for i in range(len(prompts)):
        new_tokens = output_ids[i][batch_input_length:]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True)
        if model_wrapper.model_name in gemma_models and text.startswith("model\n"):
            text = text[len("model\n"):]
        outputs.append(text.strip())

    return outputs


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
