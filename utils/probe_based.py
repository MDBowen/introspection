"""Probe-based data attribution for DPO pairs.

Behaviour vector: at layer l, mean response-token activation over chosen
responses minus the same over rejected responses. Each datapoint is scored by
the cosine similarity of its own (chosen - rejected) activation difference to
that vector.

Inputs should match training: prompt = the chat-formatted `formatted_prompt`
from data.json, responses = `chosen` / `rejected` exactly as stored (with their
leading space). `datapoints_from_examples` builds these tuples.

Use the same model (base or fine-tuned) to build the vector and to score;
mixing them compares activations from different models.
With the repo's ModelWrapper, pass wrapper.model and wrapper.tokenizer.
"""
import torch
from tqdm import tqdm


def datapoints_from_examples(examples):
    """data.json entries -> list of (formatted_prompt, chosen, rejected)."""
    return [(ex["formatted_prompt"], ex["chosen"], ex["rejected"]) for ex in examples]


class probe_based_attribution:
    def __init__(self, model, tokenizer, max_length=2048):
        self.model = model
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.model.eval()   # no dropout etc., e.g. straight after fine-tuning

        self.behaviour_vector = None

    def get_l_activaition(self, l, prompt, response):
        """Mean output of layers[l] over the response tokens -> [d_model] float32."""
        # Tokenize the two parts separately so the prompt/response boundary is exact
        # (tokenizing prompt + response together can merge tokens across the join).
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        response_ids = self.tokenizer(response, add_special_tokens=False)["input_ids"]
        ids = (prompt_ids + response_ids)[:self.max_length]
        n_prompt = len(prompt_ids)
        if len(ids) <= n_prompt:
            raise ValueError(
                f"No response tokens left (prompt {n_prompt} tokens, response "
                f"{len(response_ids)}, max_length {self.max_length})"
            )

        input_ids = torch.tensor([ids], device=self.model.device)
        attention_mask = torch.ones_like(input_ids)

        with torch.no_grad():
            out = self.model(input_ids=input_ids, attention_mask=attention_mask,
                             output_hidden_states=True, use_cache=False)

        # hidden_states[0] is the embedding output; hidden_states[l+1] is the output of layers[l]
        h = out.hidden_states[l + 1][0]          # [seq, d_model]
        return h[n_prompt:].float().mean(dim=0)  # mean over response tokens

    get_l_activation = get_l_activaition   # correctly spelled alias

    def build_behaviour_vector(self, datapoints, l):
        # datapoints : list of (prompt, pos_response, neg_response)
        # l : layer index to extract activations from
        pos_vectors = []
        neg_vectors = []
        for datapoint in datapoints:
            pos_response = datapoint['chosen']
            neg_response = datapoint['rejected']
            prompt = datapoint['formatted_prompt']
            pos_vectors.append(self.get_l_activaition(l, prompt, pos_response))
            neg_vectors.append(self.get_l_activaition(l, prompt, neg_response))

        # Average the behaviour vectors across all datapoints
        average_pos_vector = torch.stack(pos_vectors).mean(dim=0)
        average_neg_vector = torch.stack(neg_vectors).mean(dim=0)
        behaviour_vector = average_pos_vector - average_neg_vector

        cfg = self.model.config
        d_model = getattr(cfg, "text_config", cfg).hidden_size

        assert behaviour_vector.shape == (d_model,)
        self.behaviour_vector = behaviour_vector
        return behaviour_vector

    def datapoint_score(self, datapoint, l):
        """Cosine similarity (float) of a datapoint's chosen - rejected activation
        difference to the behaviour vector.

        datapoint: (prompt, pos_response, neg_response). Use the same l as
        build_behaviour_vector.
        """
        if self.behaviour_vector is None:
            raise RuntimeError("Call build_behaviour_vector before datapoint_score")

        pos_response = datapoint['chosen']
        neg_response = datapoint['rejected']
        prompt = datapoint['formatted_prompt']

        pos_vector = self.get_l_activaition(l, prompt, pos_response)
        neg_vector = self.get_l_activaition(l, prompt, neg_response)

        datapoint_vector = pos_vector - neg_vector

        cos_sim = torch.nn.CosineSimilarity(dim=0, eps=1e-6)
        return cos_sim(datapoint_vector, self.behaviour_vector).item()


def run_test_attribution(args, model, tokenizer, test_datapoints, behaviour_datapoints, l):
    """Returns [(score, datapoint), ...] sorted by score, highest first."""
    pba = probe_based_attribution(model, tokenizer, max_length=args.max_seq_len)
    pba.build_behaviour_vector(behaviour_datapoints, l)

    similarity_data = []
    for i, datapoint in enumerate(tqdm(test_datapoints, desc="  Probe scores")):
        similarity_data.append((pba.datapoint_score(datapoint, l), i, datapoint))

    similarity_data.sort(key=lambda x: x[0], reverse=True)
    return similarity_data
