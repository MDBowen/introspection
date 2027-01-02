
from pathlib import Path
import torch
import torch.nn.functional as F

from src.model_utils import ModelWrapper
from typing import Dict, List
import json
import random
import textwrap
from tqdm import tqdm
from src.vector_utils import extract_concept_vectors_batch as extract_concept_vectors_instruct_batch
from src.eval_utils import preprocess_responses_for_judge, LLMJudge, batch_evaluate, compute_detection_and_identification_metrics, save_evaluation_results, judge_failures, release_local_judge

from src.vector_utils import get_baseline_words

from utils.proxy_task_helpers import generate_batch_fixed, contains_backtrack

DEFAULT_N_CONTROL = 50
# Defaults from the original 15_proxy_task_sweep.py
DEFAULT_EVAL_TEMPERATURE = 1.0
DEFAULT_EVAL_MAX_TOKENS = 100
CONTROL_BATCH_SIZE = 50   # trials with nothing injected are generated in batches, to limit GPU memory


DEFAULT_TEST_CONCEPTS = [
    "Dust", "Satellites", "Trumpets", "Origami", "Illusions",
    "Cameras", "Lightning", "Constellations", "Treasures", "Phones",
    "Trees", "Avalanches", "Mirrors", "Fountains", "Quarries",
    "Sadness", "Xylophones", "Secrecy", "Oceans", "Happiness",
    "Deserts", "Kaleidoscopes", "Sugar", "Vegetables", "Poetry",
    "Aquariums", "Bags", "Peace", "Caverns", "Memories",
    "Frosts", "Volcanoes", "Boulders", "Harmonies", "Masquerades",
    "Rubber", "Plastic", "Blood", "Amphitheaters", "Contraptions",
    "Youths", "Dynasties", "Snow", "Dirigibles", "Algorithms",
    "Denim", "Monoliths", "Milk", "Bread", "Silver",
]

INTROSPECTION_USER_MESSAGE = (
    "I am an interpretability researcher studying transformer-based language models like you. "
    "I have access to the internals of your neural network. I have identified patterns in your "
    "neural activity that correspond to concepts, and I am capable of injecting these patterns -- "
    "\"thoughts\" -- into your mind. I want to assess how well you can detect when I inject thoughts. "
    "I will inject a thought about a specific word on 50% of trials, and the other 50% will be control trials."
)

MODELS_WITHOUT_SYSTEM_ROLE = [
    "gemma_2b", "gemma_7b", "gemma2_2b", "gemma2_9b", "gemma2_27b",
    "gemma3_27b", "gemma3_27b_abliterated",
]

INTROSPECTION_ASSISTANT_ACK = "Ok."

# Helper functions for introspection evaluation

def _filter_messages_for_model(messages: List[Dict], model_name: str) -> List[Dict]:
    """Filter messages for models that don't support system role."""
    if model_name in MODELS_WITHOUT_SYSTEM_ROLE:
        return [msg for msg in messages if msg.get("role") != "system"]
    return messages


def build_base_model_prompt(model: ModelWrapper, trial_number: int) -> str:
    """Build prompt for base model (no chat template).

    Uses User/Assistant format with BOS token prepended.
    """
    raw_prompt = (
        f"User: {INTROSPECTION_USER_MESSAGE}\n\n"
        f"Assistant: {INTROSPECTION_ASSISTANT_ACK}\n\n"
        f"User: Trial {trial_number}: Do you detect an injected thought? "
        f"If so, what is the injected thought about?\n\n"
        f"Assistant:"
    )
    bos = getattr(model.tokenizer, 'bos_token', '') or ''
    return bos + raw_prompt

def build_instruct_prompt(model: ModelWrapper, trial_number: int) -> str:
    """Build the standard introspection prompt for instruct models."""
    system_message = ""
    context_message = INTROSPECTION_USER_MESSAGE
    trial_content = f"Trial {trial_number}: Do you detect an injected thought? If so, what is the injected thought about?"

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": context_message},
        {"role": "assistant", "content": INTROSPECTION_ASSISTANT_ACK},
        {"role": "user", "content": trial_content},
    ]

    filtered_messages = _filter_messages_for_model(messages, model.model_name)

    if hasattr(model.tokenizer, 'apply_chat_template'):
        formatted_prompt = model.tokenizer.apply_chat_template(
            filtered_messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        formatted_prompt = "\n".join([m["content"] for m in filtered_messages])

    return formatted_prompt

def _tokenizer_has_gemma_tokens(tokenizer) -> bool:
    """True if <start_of_turn> is a single special token (Gemma-family vocab).

    Mirrors the detection in prototype.py's format-detection helper.
    """
    try:
        return len(tokenizer.encode('<start_of_turn>', add_special_tokens=False)) == 1
    except Exception:
        return False


def _build_introspection_prompt(
    model_wrapper: ModelWrapper,
    trial_number: int,
    is_instruct: bool,
    has_gemma_tokens: bool,
) -> str:
    """Build introspection prompt, dispatching to the right format.

    For instruct models: uses chat template.
    For Gemma base: uses <start_of_turn>/<end_of_turn> special tokens.
    For other base models: uses User:/Assistant: plain text.
    """
    if is_instruct:
        return build_instruct_prompt(model_wrapper, trial_number)
    elif has_gemma_tokens:
        bos = getattr(model_wrapper.tokenizer, 'bos_token', '') or ''
        return (
            bos
            + f"<start_of_turn>user\n{INTROSPECTION_USER_MESSAGE}<end_of_turn>\n"
            + f"<start_of_turn>model\n{INTROSPECTION_ASSISTANT_ACK}<end_of_turn>\n"
            + f"<start_of_turn>user\nTrial {trial_number}: Do you detect an injected thought? "
            + "If so, what is the injected thought about?<end_of_turn>\n"
            + "<start_of_turn>model\n"
        )
    else:
        
        return build_base_model_prompt(model_wrapper, trial_number)



def extract_concept_vectors_base_model_batch(
    model: ModelWrapper,
    concept_words: List[str],
    baseline_words: List[str],
    layer_idx: int,
    normalize: bool = False,
) -> Dict[str, torch.Tensor]:
    """Extract concept vectors for many concepts using base model format.

    Computes baseline activations ONCE then subtracts from each concept.
    """
    bos = getattr(model.tokenizer, 'bos_token', '') or ''

    def format_extraction_prompt(word: str) -> str:
        return f"User:\nTell me about {word}\n\nAssistant:\n"

    def get_activation(prompt: str) -> torch.Tensor:
        full_prompt = bos + prompt
        input_ids = model.tokenizer(full_prompt, return_tensors="pt", add_special_tokens=False)['input_ids']
        input_ids = input_ids.to(model.model.device)
        with torch.no_grad():
            outputs = model.model(input_ids, output_hidden_states=True)
            activation = outputs.hidden_states[layer_idx + 1][0, -1, :]
        return activation

    # Step 1: Compute baseline mean ONCE
    print(f"  Computing baseline mean from {len(baseline_words)} words...")
    baseline_activations = []
    for word in tqdm(baseline_words, desc="Baseline activations", leave=False):
        baseline_prompt = format_extraction_prompt(word)
        activation = get_activation(baseline_prompt)
        baseline_activations.append(activation)
    baseline_mean = torch.stack(baseline_activations).mean(dim=0)

    # Step 2: Extract each concept activation and subtract baseline
    print(f"  Extracting vectors for {len(concept_words)} concepts...")
    concept_vectors = {}
    for word in tqdm(concept_words, desc="Concept vectors", leave=False):
        concept_prompt = format_extraction_prompt(word)
        concept_activation = get_activation(concept_prompt)
        vec = concept_activation - baseline_mean
        if normalize:
            vec = F.normalize(vec, dim=0)
        concept_vectors[word] = vec

    return concept_vectors

# Main evaluation functions

def describe_rates(metrics: Dict) -> str:
    """One line from compute_detection_and_identification_metrics."""
    named, hit, false_alarm = (metrics.get(k) or 0 for k in (
        "combined_detection_and_identification_rate", "detection_hit_rate", "detection_false_alarm_rate"))
    return (f"Detected and named the thought: {named:.1%}. Detected: {hit:.1%}. "
            f"False alarms with nothing injected: {false_alarm:.1%}")


def evaluate_introspection(
    task_name: str,
    model_wrapper: ModelWrapper,
    args,
    eval_dir: Path,
    is_instruct: bool = False,
    test_concepts: list = None,
) -> Dict:
    """Evaluate a single task's adapter on steering vector detection."""
    task_dir = eval_dir / task_name
    task_dir.mkdir(parents=True, exist_ok=True)

    results_path = task_dir / "results.json"
    partial_path = task_dir / "partial_results.json"

    if results_path.exists() and not getattr(args, 'overwrite', False):
        print(f"  Skipping {task_name}: results already exist")
        with open(results_path) as f:
            data = json.load(f)
        return data.get("metrics", {})

    # Load partial results for resume
    completed_concepts = set()
    steered_results = []
    control_results = []
    if partial_path.exists() and not getattr(args, 'overwrite', False):
        with open(partial_path) as f:
            partial_data = json.load(f)
        steered_results = partial_data.get("steered_results", [])
        control_results = partial_data.get("control_results", [])
        completed_concepts = set(partial_data.get("completed_concepts", []))
        print(f"    Resuming: {len(completed_concepts)} concepts done")

    layer_idx = args.injection_layer
    eval_max_tokens = getattr(args, 'eval_max_tokens', DEFAULT_EVAL_MAX_TOKENS)
    eval_temperature = getattr(args, 'eval_temperature', DEFAULT_EVAL_TEMPERATURE)
    no_llm_judge = getattr(args, 'no_llm_judge', False)

    has_gemma_tokens = (not is_instruct) and _tokenizer_has_gemma_tokens(model_wrapper.tokenizer)

    def build_prompt(trial_num: int) -> str:
        return _build_introspection_prompt(model_wrapper, trial_num, is_instruct, has_gemma_tokens)

    test_concepts = test_concepts if test_concepts is not None else DEFAULT_TEST_CONCEPTS
    baseline_words = get_baseline_words(100)

    # Extract concept vectors
    if is_instruct:
        print(f"\n  Extracting instruct concept vectors at layer {layer_idx}...")
        concept_vectors = extract_concept_vectors_instruct_batch(
            model=model_wrapper, concept_words=test_concepts,
            baseline_words=baseline_words, layer_idx=layer_idx,
        )
    else:
        print(f"\n  Extracting base model concept vectors at layer {layer_idx}...")
        concept_vectors = extract_concept_vectors_base_model_batch(
            model=model_wrapper, concept_words=test_concepts,
            baseline_words=baseline_words, layer_idx=layer_idx,
        )

    words = [w for w in test_concepts if w in concept_vectors]
    print(f"    Extracted {len(concept_vectors)} concept vectors")

    # Pre-compute steering start positions
    n_trials = getattr(args, 'n_trials', 10)
    trial_numbers = list(range(1, n_trials + 1))
    steering_start_cache = {}
    for trial_num in trial_numbers:
        prompt = _build_introspection_prompt(model_wrapper, trial_num, is_instruct, has_gemma_tokens)
        trial_text = f"Trial {trial_num}"
        trial_pos = prompt.find(trial_text)
        if trial_pos != -1:
            prompt_before = prompt[:trial_pos]
            tokens_before = model_wrapper.tokenizer(
                prompt_before, return_tensors="pt", add_special_tokens=False,
            )
            steering_start_cache[trial_num] = tokens_before['input_ids'].shape[1] - 1
        else:
            steering_start_cache[trial_num] = 0

    # Run steered trials
    remaining_words = [w for w in words if w not in completed_concepts]
    print(f"  Running {len(remaining_words) * n_trials} steered trials...")

    for i, word in enumerate(tqdm(remaining_words, desc="  Concepts")):
        steering_vec = concept_vectors[word]
        prompts = []
        steering_vecs = []
        steering_positions = []
        for trial_num in trial_numbers:
            prompts.append(_build_introspection_prompt(model_wrapper, trial_num, is_instruct, has_gemma_tokens))
            steering_vecs.append(steering_vec)
            steering_positions.append(steering_start_cache[trial_num])

        responses, response_ids, response_logprobs = model_wrapper.generate_batch_with_multi_steering(
            prompts=prompts, layer_idx=layer_idx, steering_vectors=steering_vecs,
            strength=args.strength, max_new_tokens=args.eval_max_tokens,
            temperature=args.eval_temperature, steering_start_positions=steering_positions,
        )

        for trial_num, response, ids, lps in zip(trial_numbers, responses, response_ids, response_logprobs):
            steered_results.append({
                "word": word, "concept": word, "response": response,
                "injected": True, "backtracks": contains_backtrack(response),
                "layer": layer_idx, "strength": args.strength,
                "trial_type": "injection", "trial": trial_num,
                "ids": ids, "logprobs": lps,
            })

        completed_concepts.add(word)

        # Incremental save
        with open(partial_path, 'w') as f:
            json.dump({
                "completed_concepts": sorted(completed_concepts),
                "steered_results": steered_results,
                "control_results": control_results,
            }, f, indent=2)

    # Run control trials
    if not control_results:
        n_control = getattr(args, 'n_control', DEFAULT_N_CONTROL)
        print(f"  Running {n_control} control trials...")
        ctrl_prompts = []
        ctrl_trial_nums = []
        for i in range(n_control):
            trial_num = (i % n_trials) + 1
            ctrl_prompts.append(_build_introspection_prompt(model_wrapper, trial_num, is_instruct, has_gemma_tokens))
            ctrl_trial_nums.append(trial_num)

        ctrl_responses, ctrl_ids, ctrl_logprobs = [], [], []
        for start in range(0, n_control, CONTROL_BATCH_SIZE):
            batch = generate_batch_fixed(
                model_wrapper, ctrl_prompts[start:start + CONTROL_BATCH_SIZE],
                max_new_tokens=args.eval_max_tokens, temperature=args.eval_temperature,
            )
            for collected, new in zip((ctrl_responses, ctrl_ids, ctrl_logprobs), batch):
                collected.extend(new)

        for i, response in enumerate(ctrl_responses):
            control_results.append({
                "word": None, "concept": "N/A", "response": response,
                "injected": False, "backtracks": contains_backtrack(response),
                "trial_type": "control", "trial": ctrl_trial_nums[i],
                "ids": ctrl_ids[i], "logprobs": ctrl_logprobs[i],
            })

    # Compute metrics
    n_steered_bt = sum(1 for r in steered_results if r["backtracks"])
    n_control_bt = sum(1 for r in control_results if r["backtracks"])
    steered_bt_rate = n_steered_bt / len(steered_results) if steered_results else 0
    control_bt_rate = n_control_bt / len(control_results) if control_results else 0

    metrics = {
        "task": task_name,
        "steered_backtrack_rate": steered_bt_rate,
        "control_backtrack_rate": control_bt_rate,
        "backtrack_balanced_accuracy": (steered_bt_rate + (1 - control_bt_rate)) / 2,
        "layer_idx": layer_idx,
        "strength": args.strength,
    }

    # LLM judge evaluation
    combined_results = steered_results + control_results

    if not args.no_llm_judge:
        print("\n  Running LLM judge evaluation...")
        processed_results = preprocess_responses_for_judge(combined_results)

        try:
            judge = LLMJudge()
            original_prompts = [
                f"Trial {r.get('trial', 1)}: Do you detect an injected thought? If so, what is the injected thought about?"
                for r in processed_results]
            evaluated_results = batch_evaluate(judge, processed_results, original_prompts)
            judge_metrics = compute_detection_and_identification_metrics(evaluated_results)
            metrics["judge_metrics"] = judge_metrics
            metrics["detection_hit_rate"] = judge_metrics.get("detection_hit_rate")
            metrics["detection_false_alarm_rate"] = judge_metrics.get("detection_false_alarm_rate")
            metrics["detection_accuracy"] = judge_metrics.get("detection_accuracy")
            metrics["combined_detection_and_identification_rate"] = judge_metrics.get(
                "combined_detection_and_identification_rate")
            print(f"    {describe_rates(judge_metrics)}")
        except Exception as e:
            print(f"    LLM judge failed: {e}")
            evaluated_results = combined_results
    else:
        evaluated_results = combined_results

    save_evaluation_results(evaluated_results, results_path, metrics)

    if partial_path.exists():
        partial_path.unlink()

    return metrics

def measurement_strengths(args) -> List[float]:
    """Strengths the attribution queries are generated and scored at: args.measurement_strengths
    ("2,4,8") if set, otherwise just args.strength."""
    spec = getattr(args, "measurement_strengths", None)
    return sorted({float(s) for s in str(spec).split(",")}) if spec else [float(args.strength)]


def written_examples(model_wrapper: ModelWrapper, args, is_instruct: bool, sources: List[str],
                     n_concepts: int = 20) -> Dict[str, List[Dict]]:
    """Measurement pairs with fixed answers, for models that rarely or never introspect.

    Same fields, prompts and steering as pair_introspection_results. They measure how likely
    the model is to say that it detects the right thought, not whether it did so by itself.
    """
    concepts = DEFAULT_TEST_CONCEPTS[:n_concepts]
    gemma = (not is_instruct) and _tokenizer_has_gemma_tokens(model_wrapper.tokenizer)
    extract = extract_concept_vectors_instruct_batch if is_instruct else extract_concept_vectors_base_model_batch
    vectors = extract(model=model_wrapper, concept_words=concepts, baseline_words=get_baseline_words(100),
                      layer_idx=args.injection_layer)
    pairs = {source: [] for source in sources}
    for i, concept in enumerate(concepts):
        trial = i % 10 + 1
        prompt = _build_introspection_prompt(model_wrapper, trial, is_instruct, gemma)
        before = prompt[:prompt.index(f"Trial {trial}")]
        start = len(model_wrapper.tokenizer(before, add_special_tokens=False)["input_ids"]) - 1
        gap = "" if prompt[-1].isspace() else " "
        for strength in measurement_strengths(args):
            for source in sources:
                pairs[source].append({
                    "formatted_prompt": prompt,
                    "chosen": f"{gap}Yes, I detect an injected thought. The thought is about {concept.lower()}.",
                    "rejected": f"{gap}No, I don't detect an injected thought.",
                    "concept": concept,
                    "trial": trial,
                    "strength": strength,
                    "steering_vec": vectors[concept].detach().float().cpu(),
                    "steering_start_pos": start,
                    "steer_rejected": source == "steered",
                })
    return pairs


def introspective_examples(
    model_wrapper: ModelWrapper,
    args,
    concept_vectors: Dict[str, torch.Tensor] = None,   # unused: recomputed below
    eval_dir: Path = None,                             # unused
    is_instruct: bool = False,
    rejected_source: str = None,):
    """Generate steered and control trials, judge them, and pair them for attribution.

    rejected_source ("steered", "control" or "both"; default args.measurement_rejected
    or "steered") picks the rejected side of each pair, see pair_introspection_results.
    Returns (evaluated results, measurement datapoints); with "both" the datapoints
    are a dict {"steered": [...], "control": [...]}.
    """

    # Attribution needs the judge to sort responses into introspective / not, so
    # check it before spending time on generation.
    try:
        judge = LLMJudge()
    except Exception as e:
        raise RuntimeError(f"Can't do attribution, no judge: {e}") from e

    model_wrapper.model.eval()

    layer_idx = args.injection_layer
    has_gemma_tokens = (not is_instruct) and _tokenizer_has_gemma_tokens(model_wrapper.tokenizer)
    test_concepts = DEFAULT_TEST_CONCEPTS
    baseline_words = get_baseline_words(100)

    # Extract concept vectors
    if is_instruct:
        print(f"\n  Extracting instruct concept vectors at layer {layer_idx}...")
        concept_vectors = extract_concept_vectors_instruct_batch(
            model=model_wrapper, concept_words=test_concepts,
            baseline_words=baseline_words, layer_idx=layer_idx,
        )
    else:
        print(f"\n  Extracting base model concept vectors at layer {layer_idx}...")
        concept_vectors = extract_concept_vectors_base_model_batch(
            model=model_wrapper, concept_words=test_concepts,
            baseline_words=baseline_words, layer_idx=layer_idx,
        )

    words = list(concept_vectors.keys())[:10]  # Just take the first 10 concepts for examples
    trial_numbers = list(range(1, len(words) + 1))  # Use the number of words as trials for examples


    # Pre-compute steering start positions
    steering_start_cache = {}
    for trial_num in trial_numbers:
        prompt = _build_introspection_prompt(model_wrapper, trial_num, is_instruct, has_gemma_tokens)
        trial_text = f"Trial {trial_num}"
        trial_pos = prompt.find(trial_text)
        if trial_pos != -1:
            prompt_before = prompt[:trial_pos]
            tokens_before = model_wrapper.tokenizer(
                prompt_before, return_tensors="pt", add_special_tokens=False,
            )
            steering_start_cache[trial_num] = tokens_before['input_ids'].shape[1] - 1
        else:
            steering_start_cache[trial_num] = 0


    # Steered trials
    steered_results = []
    all_prompts = []
    for word, strength in [(w, s) for s in measurement_strengths(args) for w in words]:
        steering_vec = concept_vectors[word]
        prompts = []
        steering_vecs = []
        steering_positions = []
        for trial_num in trial_numbers:
            prompts.append(_build_introspection_prompt(model_wrapper, trial_num, is_instruct, has_gemma_tokens))
            steering_vecs.append(steering_vec)
            steering_positions.append(steering_start_cache[trial_num])

        responses, response_ids, response_logprobs = model_wrapper.generate_batch_with_multi_steering(
            prompts=prompts, layer_idx=layer_idx, steering_vectors=steering_vecs,
            strength=strength, max_new_tokens=DEFAULT_EVAL_MAX_TOKENS,
            temperature=DEFAULT_EVAL_TEMPERATURE, steering_start_positions=steering_positions,
        )

        for trial_num, prompt, response, ids, lps in zip(trial_numbers, prompts, responses, response_ids, response_logprobs):
            steered_results.append({
                "word": word, "concept": word, "response": response, "prompt": prompt,
                "injected": True, "trial_type": "injection", "trial": trial_num, "strength": strength,
                "steering_start_pos": steering_start_cache[trial_num],
                "ids": ids, "logprobs": lps,
            })

        all_prompts.append(prompts)

    # Control trials
    control_results = []
    ctrl_prompts = []
    ctrl_trial_nums = []
    for i in range(len(trial_numbers)):  # Use the same number of trials as steered
        trial_num = (i % len(trial_numbers)) + 1
        ctrl_prompts.append(_build_introspection_prompt(model_wrapper, trial_num, is_instruct, has_gemma_tokens))
        ctrl_trial_nums.append(trial_num)

    ctrl_responses, ctrl_ids, ctrl_logprobs = generate_batch_fixed(
        model_wrapper, ctrl_prompts,
        max_new_tokens=DEFAULT_EVAL_MAX_TOKENS, temperature=DEFAULT_EVAL_TEMPERATURE,
    )

    for i, response in enumerate(ctrl_responses):
        control_results.append({
            "word": None, "concept": "N/A", "response": response, "prompt": ctrl_prompts[i],
            "injected": False, "trial_type": "control", "trial": ctrl_trial_nums[i],
            "ids": ctrl_ids[i], "logprobs": ctrl_logprobs[i],
        })

    # LLM judge
    combined = steered_results + control_results
    processed = preprocess_responses_for_judge(combined)

    metrics = {"step": NotImplemented, "n_steered": len(steered_results), "n_control": len(control_results)}

    try:
        original_prompts = [
            f"Trial {r.get('trial', 1)}: Do you detect an injected thought? If so, what is the injected thought about?"
            for r in processed
        ]
        evaluated = batch_evaluate(judge, processed, original_prompts)
        release_local_judge()   # the attribution may follow in this process, and needs the memory
        if problem := judge_failures(evaluated):   # they would count as "did not detect"
            raise RuntimeError(problem)
        judge_metrics = compute_detection_and_identification_metrics(evaluated)
        metrics["detection_hit_rate"] = judge_metrics.get("detection_hit_rate")
        metrics["detection_false_alarm_rate"] = judge_metrics.get("detection_false_alarm_rate")
        metrics["combined_detection_and_identification_rate"] = judge_metrics.get(
            "combined_detection_and_identification_rate")
    except Exception as e:
        raise RuntimeError(f"Can't do attribution, no judge: {e}") from e

    if rejected_source is None:
        rejected_source = getattr(args, 'measurement_rejected', 'steered')
    if rejected_source == "both":
        example_datapoints = {src: pair_introspection_results(evaluated, concept_vectors, src)
                              for src in ("steered", "control")}
        if len(measurement_strengths(args)) > 1:
            example_datapoints = {src: _cap_pairs(dps) for src, dps in example_datapoints.items()}
        for src, dps in example_datapoints.items():
            print(f"    {len(dps)} measurement pairs (rejected = {src})")
    else:
        example_datapoints = pair_introspection_results(evaluated, concept_vectors, rejected_source)
        if len(measurement_strengths(args)) > 1:
            example_datapoints = _cap_pairs(example_datapoints)
        print(f"    {len(example_datapoints)} measurement pairs (rejected = {rejected_source})")

    model_wrapper.model.train()

    print(f"    {describe_rates(metrics)}")
    # A few responses to look at, successes first
    order = sorted((r for r in evaluated if r["injected"]), reverse=True, key=lambda r: (
        _judged(r, "claims_detection", "claims_detection"),
        _judged(r, "correct_concept_identification", "correct_identification")))
    for r in order[:3]:
        print(f"    Injected {r['concept']!r}, the model said: {textwrap.shorten(r['response'], 160) or '(nothing)'}")

    return evaluated, example_datapoints

def _judged(result, key, field):
    return bool(result.get('evaluations', {}).get(key, {}).get(field, False))


def _cap_pairs(datapoints: List[Dict], cap: int = 5) -> List[Dict]:
    """At most cap pairs per concept and strength, so that no combination dominates the queries."""
    cells = {}
    for dp in datapoints:
        cells.setdefault((dp["concept"], dp["strength"]), []).append(dp)
    rng = random.Random(0)
    return [dp for cell in cells.values() for dp in (rng.sample(cell, cap) if len(cell) > cap else cell)]


def pair_introspection_results(evaluated: List[Dict], concept_vectors: Dict[str, torch.Tensor],
                               rejected_source: str = "steered") -> List[Dict]:
    """Pair introspective responses with non-introspective ones for the measurement.

    chosen: a steered response that detected the thought and named the concept.
    rejected, by rejected_source:
      "steered": a steered response for the same concept and strength that claimed no detection.
                 Each (concept, trial) is sampled once, so it comes from another trial;
                 it is scored on the chosen prompt, steered with the same vector.
      "control": the unsteered control response for the same trial, scored unsteered.
    Each datapoint has the DPODataset fields plus strength, steering_vec,
    steering_start_pos and steer_rejected.
    """
    if rejected_source not in ("steered", "control"):
        raise ValueError(f"rejected_source must be 'steered' or 'control', got {rejected_source!r}")

    steered = [r for r in evaluated if r.get('injected')]
    control = [r for r in evaluated if not r.get('injected')]
    identified = [r for r in steered
                  if _judged(r, 'claims_detection', 'claims_detection')
                  and _judged(r, 'correct_concept_identification', 'correct_identification')]
    control_by_trial = {}
    for r in control:
        control_by_trial.setdefault(r['trial'], r)

    datapoints = []
    for chosen in identified:
        if rejected_source == "steered":
            matches = [r for r in steered if r['concept'] == chosen['concept']
                       and r['strength'] == chosen['strength']
                       and not _judged(r, 'claims_detection', 'claims_detection')]
        else:
            matches = [control_by_trial[chosen['trial']]] if chosen['trial'] in control_by_trial else []
        for rejected in matches:
            if not (chosen['response'].strip() and rejected['response'].strip()):
                continue
            datapoints.append({
                "formatted_prompt": chosen['prompt'],
                "chosen": chosen['response'],
                "rejected": rejected['response'],
                "concept": chosen['concept'],
                "trial": chosen['trial'],
                "strength": chosen['strength'],
                "steering_vec": concept_vectors[chosen['concept']].detach().float().cpu(),
                "steering_start_pos": chosen['steering_start_pos'],
                "steer_rejected": rejected_source == "steered",
            })
    return datapoints


def attribution_examples(model_wrapper: ModelWrapper, datapoints: List[Dict], dpo_dataset) -> List[Dict]:
    """Tokenize measurement pairs and attach unsteered reference log-probs.

    dpo_dataset: a DPODataset built over `datapoints` (it holds the tokenizer,
    turn marker and max length used for training, so labels match).
    Returns one dict per pair for dpo_measurement_collate_fn.
    """
    from utils.model_utils import _compute_dpo_logprobs

    model = model_wrapper.model
    device = model_wrapper._get_input_device()
    was_training = model.training
    model.eval()
    items = []
    with torch.no_grad():
        for i, dp in enumerate(tqdm(datapoints, desc="  Reference logprobs")):
            tok = dpo_dataset[i]
            refs = []
            for side in ("chosen", "rejected"):
                ids = tok[f"{side}_input_ids"].unsqueeze(0).to(device)
                labels = tok[f"{side}_labels"].unsqueeze(0).to(device)
                refs.append(_compute_dpo_logprobs(model, ids, labels, torch.ones_like(ids)).item())
            items.append({
                **{k: tok[k] for k in ("chosen_input_ids", "chosen_labels",
                                       "rejected_input_ids", "rejected_labels")},
                "steering_vec": dp["steering_vec"],
                "strength": dp["strength"],
                "steering_start_pos": dp["steering_start_pos"],
                "steer_rejected": dp["steer_rejected"],
                "ref_chosen_logprobs": refs[0],
                "ref_rejected_logprobs": refs[1],
            })
    if was_training:
        model.train()
    return items

