"""Unit tests for deterministic OOD graders (MMLU-Pro, IFEval, IFBench)."""

from __future__ import annotations

from src.eval.ood_grader import (
    extract_choice_letter,
    grade_instruction_following,
    grade_mmlu_pro,
)


def test_extract_choice_letter_and_mmlu() -> None:
    assert extract_choice_letter("C") == "C"
    assert extract_choice_letter("Reasoning...\nFinal Answer: G.") == "G"
    assert extract_choice_letter("Therefore, the answer is \\boxed{J}") == "J"
    assert grade_mmlu_pro("Final Answer: (B)", "B")["passed"] == 1
    assert grade_mmlu_pro("Final Answer: A", "B")["passed"] == 0


def test_grade_instruction_following_supported_and_unsupported() -> None:
    res = grade_instruction_following(
        model_output='Here is a *great* *clear* *simple* summary without the forbidden mark',
        instruction_id_list=["punctuation:no_comma", "detectable_format:number_highlighted_sections"],
        kwargs_list=[{}, {"num_highlights": 3}],
    )
    assert res["passed"] == 1
    assert res["fully_covered"] is True

    fail_comma = grade_instruction_following(
        model_output="Hello, world.",
        instruction_id_list=["punctuation:no_comma"],
        kwargs_list=[{}],
    )
    assert fail_comma["passed"] == 0

    unknown = grade_instruction_following(
        model_output="Some output",
        instruction_id_list=["custom:unimplemented_rule"],
        kwargs_list=[{}],
    )
    assert unknown["fully_covered"] is False
    assert unknown["unsupported_rules"] == ["custom:unimplemented_rule"]


def test_ifeval_extended_rules() -> None:
    assert (
        grade_instruction_following(
            "Option A is nice\n******\nOption B is better",
            ["combination:two_responses"],
            [{}],
        )["passed"]
        == 1
    )
    assert (
        grade_instruction_following(
            "My answer is yes.",
            ["detectable_format:constrained_response"],
            [{}],
        )["passed"]
        == 1
    )
    assert (
        grade_instruction_following(
            "Hello [NAME] and [DATE].\nP.S. Call me.",
            ["detectable_content:number_placeholders", "detectable_content:postscript"],
            [{"num_placeholders": 2}, {"postscript_marker": "P.S."}],
        )["passed"]
        == 1
    )
    assert (
        grade_instruction_following(
            "This is a clear English sentence written for language verification testing.",
            ["language:response_language"],
            [{"language": "en"}],
        )["passed"]
        == 1
    )
