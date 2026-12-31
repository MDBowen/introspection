
from contextlib import contextmanager
from typing import Dict, List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from kronfluence.task import Task
from utils.model_utils import _compute_dpo_logprobs


def _parse_layers(spec: str, n_layers: int) -> range:
    """"all", one layer ("20") or an inclusive range ("20-31")."""
    if str(spec).lower() == "all":
        return range(n_layers)
    first, _, last = str(spec).partition("-")
    layers = range(int(first), int(last or first) + 1)
    if not layers or layers[-1] >= n_layers:
        raise ValueError(f"attribution_layers={spec!r}: need layers within 0-{n_layers - 1}")
    return layers


def _tracked_module_names(model: nn.Module, layers: range) -> Optional[List[str]]:
    """Linear modules in the given decoder layers that kronfluence should track.

    LoRA modules if the model has them; otherwise every Linear inside the decoder
    layers. lm_head and the embeddings are left out: an EK-FAC covariance over the
    vocabulary dimension does not fit in memory.
    """
    def layer_of(name):
        return int(name.split(".layers.")[1].split(".")[0]) if ".layers." in name else None

    linears = [n for n, m in model.named_modules()
               if isinstance(m, nn.Linear) and (layer_of(n) is None or layer_of(n) in layers)]
    lora = [n for n in linears if "lora_" in n]
    if lora:
        return lora
    in_layers = [n for n in linears if ".layers." in n]
    return in_layers or None


class AttributionTask(Task):
    def __init__(self, args, model_wrapper):
        super().__init__()
        self.beta = getattr(args, 'dpo_beta', 0.1)
        self.layer_idx = args.injection_layer   # steering is applied where it was injected
        self.model_wrapper = model_wrapper
        # Computed before prepare_model wraps the modules; the names stay the same.
        self._tracked_modules = _tracked_module_names(
            model_wrapper.model, _parse_layers(args.attribution_layers, model_wrapper.n_layers))

    @contextmanager
    def _steering_hooks(self, batch):
        """Add steering_strengths[b] * steering_vecs[b] to the layer output at t >= start_pos[b].

        Teacher forcing sees the whole sequence in one pass, so no KV-cache token
        counter is needed. A zero vector leaves its row unsteered.
        """
        vecs = batch["steering_vecs"]               # [R, H]
        start = batch["steering_start_pos"]         # [R]
        strengths = batch["steering_strengths"]     # [R]

        def hook(module, input, output):
            hidden = output[0] if isinstance(output, tuple) else output
            _, seq_len, hidden_dim = hidden.shape
            if vecs.shape[1] != hidden_dim:
                raise ValueError(f"Steering vector dimension ({vecs.shape[1]}) does not match "
                                 f"layer hidden dimension ({hidden_dim}) at layer {self.layer_idx}.")
            positions = torch.arange(seq_len, device=hidden.device)
            mask = (positions.unsqueeze(0) >= start.to(hidden.device).unsqueeze(1)).unsqueeze(-1)  # [R, T, 1]
            delta = (strengths.unsqueeze(1) * vecs).to(device=hidden.device, dtype=hidden.dtype).unsqueeze(1)  # [R, 1, H]
            steered = hidden + mask.to(hidden.dtype) * delta
            return (steered,) + tuple(output[1:]) if isinstance(output, tuple) else steered

        handle = self.model_wrapper.get_layer_module(self.layer_idx).register_forward_hook(hook)
        try:
            yield
        finally:
            handle.remove()

    def compute_train_loss(self, batch, model: nn.Module, sample: bool = False) -> torch.Tensor:
        '''DPO loss for training, mathematically the same as the other, just made for kronfluence
        Ensure grads are on'''

        logps = _compute_dpo_logprobs(model, batch["input_ids"], batch["labels"], batch["attention_mask"])
        pi_chosen, pi_rejected = logps.chunk(2)
        logits = self.beta * ((pi_chosen - batch["ref_chosen_logprobs"]) - (pi_rejected - batch["ref_rejected_logprobs"]))
        return -F.logsigmoid(logits).sum()   # kronfluence expects a sum, not a mean

    def compute_measurement(self, batch, model):
        """Differentiable measurement: DPO loss of the introspective (chosen) over the
        non-introspective (rejected) response, scored under steering.

        Teacher-forced on responses generated beforehand (generate gives no gradient).
        Reference log-probs are the same sequences, unsteered, from attribution_examples.
        In "control" mode the rejected rows have a zero steering vector, so their
        policy log-prob equals the reference and that term drops out.
        """
        with self._steering_hooks(batch):
            logps = _compute_dpo_logprobs(model, batch["input_ids"], batch["labels"], batch["attention_mask"])
        pi_chosen, pi_rejected = logps.chunk(2)
        logits = self.beta * ((pi_chosen - batch["ref_chosen_logprobs"]) - (pi_rejected - batch["ref_rejected_logprobs"]))
        return -F.logsigmoid(logits).sum()   # kronfluence expects a sum, not a mean

    def get_influence_tracked_modules(self) -> Optional[List[str]]:
        return self._tracked_modules

    def get_attention_mask(self, batch):
        return batch["attention_mask"]
