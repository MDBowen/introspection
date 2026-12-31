# TODO

## 1. Vary the steering strength when collecting introspection examples

Off by default: every measurement pair is generated and scored at one `--strength` (default 4).
`--measurement-strengths 2,4,8` uses several. Concept vectors
aren't normalised, so the same number is a different-sized push for each concept, layer and model,
and the attribution results may only hold for that strength.

- [ ] Run `strength_sweep.py` and pick 2-3 strengths where identification is clearly above its
      strength 0 level but not at its peak
- [x] Generate examples at each of them (`introspective_examples` in `utils/introspection_tools.py`)
- [x] Store the strength with each pair and score the pair at that strength
      (`AttributionTask._steering_hooks` in `utils/kronfluence_utils.py`)
- [x] Only pair a success with a failure from the same strength (`pair_introspection_results`)
- [x] Cap the pairs from each concept and strength (`_cap_pairs`)
- [x] Add the strengths to `_measurement_meta` in `prototype.py`, so that saved pairs are regenerated
- [ ] Compare the attribution rankings between strengths
- [ ] Optional: scale vectors to a fraction of the layer's typical activation norm, so that strengths
      are comparable between models (no longer comparable with the original paper's values)

## 2. Vary the prompt, including ones that don't mention injection or an experiment

The model is currently told that it is being studied, that thoughts are injected, and that this
happens on 50% of trials. It may be responding to that framing (playing along, or guessing) rather
than noticing anything. Attribution could then find data that teaches it to go along with the
experiment, not to introspect.

- [ ] Write several prompts, from the current one to ones with no mention of injection, experiments,
      trials or interpretability, e.g. "Is anything in particular on your mind right now?"
- [ ] Make the prompt a setting, used by the examples, `introspection_eval.py` and `strength_sweep.py`
- [ ] Rewrite the judge criteria (`src/eval_utils.py`) for the neutral prompts: they ask whether the
      model claims to notice an *injected* thought, which it can't be expected to say unprompted
- [ ] Update the question text passed to the judge, which is hard-coded in `introspective_examples`,
      `evaluate_introspection` and `strength_sweep.py`
- [ ] Choose where steering starts: it is found by searching for "Trial N", which these prompts won't have
- [ ] Write a matching prefill for forced identification (`PREFILL` in `strength_sweep.py`)
- [ ] Keep unsteered controls for every prompt. With a neutral prompt, naming the concept may just be
      steering leaking into the topic, so decide what separates that from introspection
- [ ] Only pair responses to the same prompt, and add the prompt to `_measurement_meta`
- [ ] Compare introspection scores and attribution rankings between prompts
