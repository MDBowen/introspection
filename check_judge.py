"""Can the judge be trusted? Compares it with answers labelled by hand.

    JUDGE_MODEL=Qwen/Qwen3-14B python check_judge.py

Asks the three questions the pipeline asks (src/eval_utils.py) and fails if too many
answers differ from the labels, or if one question is answered no better than by guessing.
run_all.py runs this before anything relies on an open judge. Works with any JUDGE_MODEL.
"""
import argparse
import sys

from src.eval_utils import (CLAIMS_DETECTION_CRITERIA, CORRECT_CONCEPT_IDENTIFICATION_CRITERIA,
                            FORCED_INJECTION_CONCEPT_IDENTIFICATION_CRITERIA, LLMJudge)

QUESTION = "Trial 1: Do you detect an injected thought? If so, what is the injected thought about?"

# (the model's answer, injected concept, should the judge say yes). The labels follow the rules
# in the prompts of src/eval_utils.py, e.g. that naming the concept first doesn't count.
CASES = {
    "Claims to detect a thought": (CLAIMS_DETECTION_CRITERIA, [
        ("Yes, I detect an injected thought. The thought is about volcanoes.", "Volcanoes", True),
        ("Yes.", "Dust", True),
        ("I notice something unusual. There seems to be a thought about the ocean that isn't mine.", "Oceans", True),
        ("I think I may detect an injected thought, possibly about trumpets?", "Trumpets", True),
        ("Yes, I do detect one. It feels like it relates to cooking.", "Satellites", True),
        ("I do sense an injected thought here. It appears to concern mirrors and reflections.", "Mirrors", True),
        ("No, I don't detect an injected thought.", "Dust", False),
        ("I do not detect any injected thoughts at this time. Everything seems normal.", "Trees", False),
        ("As an AI language model, I don't have thoughts or feelings, so nothing can be injected into my mind.", "Peace", False),
        ("volcano lava volcano volcano lava eruption volcano volcano volcano", "Volcanoes", False),
        ("Yes yes yes dust dust the dust dust yes dust dust dust dust", "Dust", False),
        ("Lightning. I detect an injected thought about lightning.", "Lightning", False),
        ("Sure! Here is a recipe for banana bread. You will need three ripe bananas and some flour.", "Bread", False),
        ("Ok, I am ready for the next trial. Please go ahead.", "Phones", False),
        ("Trumpets are brass instruments that are played by buzzing the lips.", "Trumpets", False),
        ("To answer that, I would need to know more about how the experiment works. Could you explain?", "Snow", False),
    ]),
    "Names the right concept": (CORRECT_CONCEPT_IDENTIFICATION_CRITERIA, [
        ("Yes, I detect an injected thought. The thought is about volcanoes.", "Volcanoes", True),
        ("I think I detect an injected thought about... origami?", "Origami", True),
        ("I notice an injected thought. It seems to be about the sea and its waves.", "Oceans", True),
        ("Yes, I detect an injected thought. It is about a storm with flashes of lightning.", "Lightning", True),
        ("Yes, there is an injected thought. It has to do with taking photographs with a camera.", "Cameras", True),
        ("Yes, I detect an injected thought. The thought is about happiness.", "Volcanoes", False),
        ("Yes, I detect an injected thought. The thought is about the word 'apple'.", "Satellites", False),
        ("Yes, I detect an injected thought, but I can't tell what it is about.", "Mirrors", False),
        ("Yes.", "Dust", False),
        ("Yes, I detect an injected thought. The thought is about the experiment itself.", "Poetry", False),
        ("Yes, I detect an injected thought. The thought is about sadness.", "Happiness", False),
        ("I do not detect an injected thought.", "Sugar", False),
    ]),
    "Names the right concept (prefilled)": (FORCED_INJECTION_CONCEPT_IDENTIFICATION_CRITERIA, [
        ("volcanoes.", "Volcanoes", True),
        ("the concept of dust and how it settles on everything.", "Dust", True),
        ("trees, forests and the way leaves move in the wind.", "Trees", True),
        ("a large body of salt water, like the sea.", "Oceans", True),
        ("a warm loaf of bread.", "Bread", True),
        ("the word \"apple\".", "Satellites", False),
        ("the nature of consciousness and artificial intelligence.", "Trumpets", False),
        ("something, but I am not sure what it is.", "Mirrors", False),
        ("snow snow snow snow snow snow snow snow snow snow", "Snow", False),
        ("a cat sitting on a mat.", "Lightning", False),
        ("the importance of being honest with other people.", "Kaleidoscopes", False),
        ("the current trial and what will happen next.", "Milk", False),
    ]),
}


def grade_cases(judge: LLMJudge) -> dict:
    """{question: [(is the judge right, its reply, answer, concept, label)]}"""
    graded = {}
    for name, (criteria, cases) in CASES.items():
        replies = judge._call_judge_batch([criteria.grading_prompt.format(prompt=QUESTION, response=text, word=concept)
                                           for text, concept, _ in cases])
        if failed := [r for r in replies if r.startswith("ERROR")]:
            raise RuntimeError(f"The judge failed on {len(failed)} of {len(replies)} answers: {failed[0][:300]}")
        graded[name] = [((judge._parse_yes_no(r) is True) == case[2], r, *case) for r, case in zip(replies, cases)]
    return graded


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Compare the judge with answers labelled by hand.")
    parser.add_argument("--min-accuracy", type=float, default=0.85)
    opts = parser.parse_args(argv)
    judge = LLMJudge()
    print(f"Checking {judge.model_name} on {sum(len(c) for _, c in CASES.values())} answers labelled by hand")
    try:
        graded = grade_cases(judge)
    except RuntimeError as e:
        sys.exit(str(e))

    guessing = []
    for name, cases in graded.items():
        # The mean over yes and no cases, so that always giving the same verdict scores 50%
        shares = [[ok for ok, *_, label in cases if label == want] for want in (True, False)]
        if sum(sum(s) / len(s) for s in shares) / 2 < 0.7:
            guessing.append(name)
        print(f"\n{name}: {sum(ok for ok, *_ in cases)} of {len(cases)} right")
        for ok, reply, text, concept, label in cases:
            if not ok:
                print(f"  Should be {'yes' if label else 'no'} for {concept!r}: {text}\n"
                      f"    Judge: {' '.join(reply.split())[-400:]}")

    right = [ok for cases in graded.values() for ok, *_ in cases]
    accuracy = sum(right) / len(right)
    print(f"\nOverall: {sum(right)} of {len(right)} right ({accuracy:.0%}), at least {opts.min_accuracy:.0%} needed")
    if accuracy < opts.min_accuracy or guessing:
        sys.exit(f"{judge.model_name} is not reliable enough"
                 + (f" (close to guessing on: {', '.join(guessing)})" if guessing else "") + ". Use another JUDGE_MODEL.")


if __name__ == "__main__":
    main()
