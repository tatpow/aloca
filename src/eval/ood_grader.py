"""Deterministic binary graders for OOD control slices (MMLU-Pro, IFEval, IFBench)."""

from __future__ import annotations

import json
import re
from typing import Any

_ANSWER_PATTERNS = [
    re.compile(r"(?:final\s+answer|answer)\s*(?:is|:)\s*\**\(?([A-J])\)?\**", re.IGNORECASE),
    re.compile(r"\\boxed\{\s*([A-J])\s*\}"),
    re.compile(r"^\s*\(?([A-J])\)?\s*(?:[.)]|$)", re.MULTILINE),
]


def extract_choice_letter(text: str) -> str | None:
    """Extract multiple-choice option letter A-J from model output."""
    if not text or not text.strip():
        return None
    cleaned = text.strip()
    if len(cleaned) == 1 and cleaned.upper() in "ABCDEFGHIJ":
        return cleaned.upper()
    for pat in _ANSWER_PATTERNS:
        matches = pat.findall(cleaned)
        if matches:
            return matches[-1].upper()
    standalone = re.findall(r"\b([A-J])\b", cleaned)
    if standalone:
        return standalone[-1].upper()
    return None


def grade_mmlu_pro(model_output: str, gold_letter: str) -> dict[str, Any]:
    """Grade MMLU-Pro response strictly against gold choice letter A-J (binary 0/1)."""
    pred = extract_choice_letter(model_output)
    gold = gold_letter.strip().upper()
    passed = 1 if pred == gold else 0
    return {
        "passed": passed,
        "pred_letter": pred,
        "gold_letter": gold,
        "error": None if passed else ("no_letter_found" if pred is None else "wrong_letter"),
    }


def _check_relation(count: int, target: int, relation: str) -> bool:
    rel = (relation or "").strip().lower()
    if rel == "at least":
        return count >= target
    if rel == "less than":
        return count < target
    if rel == "at most":
        return count <= target
    if rel == "exact":
        return count == target
    return count >= target


def _check_single_instruction(text: str, instr_id: str, kw: dict[str, Any]) -> bool | None:
    """Verify a single IFEval / IFBench instruction ID deterministically.

    Returns True/False for supported rules, or None if the rule ID is not implemented.
    """
    kw = {k: v for k, v in (kw or {}).items() if v is not None}

    if instr_id == "punctuation:no_comma":
        return "," not in text

    if instr_id == "length_constraints:number_words":
        words = text.split()
        return _check_relation(len(words), int(kw.get("num_words", 0)), kw.get("relation", "at least"))

    if instr_id == "length_constraints:number_sentences":
        sents = [s for s in re.split(r"[.!?]+", text.strip()) if s.strip()]
        return _check_relation(len(sents), int(kw.get("num_sentences", 0)), kw.get("relation", "at least"))

    if instr_id == "length_constraints:number_paragraphs":
        paras = [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
        return len(paras) == int(kw.get("num_paragraphs", 1))

    if instr_id == "length_constraints:nth_paragraph_first_word":
        paras = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
        num_p = int(kw.get("num_paragraphs", 1))
        nth = int(kw.get("nth_paragraph", 1))
        first_w = str(kw.get("first_word", "")).strip().lower()
        if len(paras) != num_p or nth < 1 or nth > len(paras):
            return False
        words = re.findall(r"\w+", paras[nth - 1].lower())
        return bool(words) and words[0] == first_w

    if instr_id == "detectable_format:json_format":
        candidate = text.strip()
        fence = re.search(r"```(?:json)?\s*(.*?)\s*```", candidate, re.DOTALL | re.IGNORECASE)
        if fence:
            candidate = fence.group(1).strip()
        try:
            json.loads(candidate)
            return True
        except json.JSONDecodeError:
            return False

    if instr_id == "detectable_format:number_highlighted_sections":
        num = int(kw.get("num_highlights", 1))
        highlights = re.findall(r"\*[^*\n]+\*", text)
        return len(highlights) >= num

    if instr_id == "detectable_format:number_bullet_lists":
        num = int(kw.get("num_bullets", 1))
        bullets = re.findall(r"(?m)^\s*(?:[-*]|\d+\.)\s+", text)
        return len(bullets) == num

    if instr_id == "detectable_format:title":
        return bool(re.search(r"<<.+?>>", text))

    if instr_id == "detectable_format:multiple_sections":
        splitter = str(kw.get("section_spliter", "Section"))
        num_sections = int(kw.get("num_sections", 1))
        matches = re.findall(rf"{re.escape(splitter)}\s+\d+", text, re.IGNORECASE)
        return len(matches) >= num_sections

    if instr_id == "detectable_format:constrained_response":
        options = ("my answer is yes.", "my answer is no.", "my answer is maybe.")
        low = text.lower()
        return any(opt in low for opt in options)

    if instr_id == "detectable_content:number_placeholders":
        num = int(kw.get("num_placeholders", 1))
        placeholders = re.findall(r"\[[^\[\]]+\]", text)
        return len(placeholders) >= num

    if instr_id == "detectable_content:postscript":
        marker = str(kw.get("postscript_marker", "P.S.")).strip()
        # Accept minor spacing/punctuation differences like P.S. / PS: / P.P.S.
        escaped = re.escape(marker)
        return bool(re.search(escaped, text, re.IGNORECASE))

    if instr_id == "keywords:existence":
        keywords = kw.get("keywords", [])
        low = text.lower()
        return all(str(k).lower() in low for k in keywords)

    if instr_id == "keywords:forbidden_words":
        forbidden = kw.get("forbidden_words", [])
        low = text.lower()
        return all(re.search(rf"\b{re.escape(str(w).lower())}\b", low) is None for w in forbidden)

    if instr_id == "keywords:frequency":
        word = str(kw.get("keyword", "")).lower()
        freq = int(kw.get("frequency", 1))
        rel = kw.get("relation", "at least")
        count = len(re.findall(rf"\b{re.escape(word)}\b", text.lower()))
        return _check_relation(count, freq, rel)

    if instr_id == "keywords:letter_frequency":
        letter = str(kw.get("letter", "")).lower()
        freq = int(kw.get("let_frequency", 1))
        rel = kw.get("let_relation", "at least")
        if not letter:
            return False
        count = text.lower().count(letter)
        return _check_relation(count, freq, rel)

    if instr_id == "change_case:english_lowercase":
        return text == text.lower()

    if instr_id == "change_case:english_capital":
        return text == text.upper()

    if instr_id == "change_case:capital_word_frequency":
        freq = int(kw.get("capital_frequency", 1))
        rel = kw.get("capital_relation", "at least")
        words = re.findall(r"\b[A-Z]{2,}\b", text)
        return _check_relation(len(words), freq, rel)

    if instr_id == "combination:repeat_prompt":
        prompt_to_repeat = str(kw.get("prompt_to_repeat", "")).strip()
        if not prompt_to_repeat:
            return False
        return text.strip().lower().startswith(prompt_to_repeat.lower())

    if instr_id == "combination:two_responses":
        parts = [p.strip() for p in text.split("******") if p.strip()]
        return len(parts) == 2 and parts[0].lower() != parts[1].lower()

    if instr_id == "language:response_language":
        target_lang = str(kw.get("language", "en")).strip().lower()
        if not text.strip():
            return False
        try:
            from langdetect import detect

            detected = detect(text).lower()
            return detected == target_lang or detected.startswith(target_lang + "-")
        except Exception:  # noqa: BLE001
            return False

    if instr_id == "startend:end_checker":
        phrase = str(kw.get("end_phrase", "")).strip().lower()
        return text.strip().lower().endswith(phrase)

    if instr_id == "startend:quotation":
        stripped = text.strip()
        return len(stripped) >= 2 and stripped[0] == '"' and stripped[-1] == '"'

    if instr_id == "count:keywords_multiple":
        keywords = kw.get("keywords", [])
        target = int(kw.get("N", kw.get("frequency", 1)))
        low = text.lower()
        total = sum(len(re.findall(rf"\b{re.escape(str(k).lower())}\b", low)) for k in keywords)
        return total >= target

    return None


def grade_instruction_following(
    model_output: str,
    instruction_id_list: list[str],
    kwargs_list: list[dict[str, Any]],
) -> dict[str, Any]:
    """Grade IFEval / IFBench constraints deterministically.

    Explicitly reports any unsupported rule IDs instead of silently ignoring them.
    """
    results: list[bool] = []
    unsupported: list[str] = []
    for idx, instr_id in enumerate(instruction_id_list):
        kw = kwargs_list[idx] if idx < len(kwargs_list) else {}
        verdict = _check_single_instruction(model_output, instr_id, kw)
        if verdict is None:
            unsupported.append(instr_id)
        else:
            results.append(verdict)

    all_supported = len(unsupported) == 0
    strict_pass = 1 if (all_supported and all(results)) else 0
    return {
        "passed": strict_pass,
        "supported_passed": sum(1 for r in results if r),
        "supported_total": len(results),
        "unsupported_rules": unsupported,
        "fully_covered": all_supported,
    }
