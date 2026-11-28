"""Reliable audio-phrase to OCR bounding-box matching for selective highlighting."""

from __future__ import annotations

import logging
import re
from typing import List, Optional, Tuple

from schemas import BoundingBox, OCRTextElement

logger = logging.getLogger("automated_annotation.matcher")

_CHAR_WEIGHTS = {
    "i": 0.45,
    "l": 0.45,
    "1": 0.58,
    ".": 0.4,
    ",": 0.4,
    ":": 0.4,
    ";": 0.4,
    "!": 0.45,
    " ": 0.55,
    "f": 0.6,
    "j": 0.5,
    "r": 0.65,
    "t": 0.6,
    "I": 0.48,
    "m": 1.35,
    "w": 1.3,
    "M": 1.4,
    "W": 1.45,
}


_ONES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_SCALES = {"hundred": 100, "thousand": 1000}


def normalize_spoken_numbers(text: str) -> str:
    """Convert spoken English number phrases (e.g. 'twenty five', 'two point five', 'minus 4')
    into canonical numeric strings while preserving surrounding words and units.
    """
    s = text.lower().strip()
    s = s.replace("-", " - ") if not re.search(r"(?:^|\s)-\d", s) else s
    tokens = re.findall(r"[a-zA-Z]+|[-+]?\d+(?:\.\d+)?|[^\s\w]", s)
    out: List[str] = []
    i = 0

    def _parse_int_words(start_idx: int) -> Tuple[Optional[int], int]:
        idx = start_idx
        current = 0
        total = 0
        found = False
        while idx < len(tokens):
            tok = tokens[idx]
            if tok in _ONES:
                current += _ONES[tok]
                found = True
            elif tok in _TENS:
                current += _TENS[tok]
                found = True
            elif tok == "hundred" and found:
                current = max(1, current) * 100
            elif tok == "thousand" and found:
                total += max(1, current) * 1000
                current = 0
            elif tok == "and" and found and idx + 1 < len(tokens) and (
                tokens[idx + 1] in _ONES or tokens[idx + 1] in _TENS
            ):
                pass
            else:
                break
            idx += 1
        if not found:
            return None, start_idx
        return total + current, idx

    while i < len(tokens):
        tok = tokens[i]
        is_neg = False
        if tok in ("minus", "negative") and i + 1 < len(tokens):
            nxt = tokens[i + 1]
            if nxt in _ONES or nxt in _TENS or re.fullmatch(r"\d+(?:\.\d+)?", nxt):
                is_neg = True
                i += 1
                tok = tokens[i]

        num_val, next_i = _parse_int_words(i)
        if num_val is not None:
            # Check for 'point <digits>'
            if next_i + 1 < len(tokens) and tokens[next_i] == "point":
                frac_digits: List[str] = []
                k = next_i + 1
                while k < len(tokens):
                    ft = tokens[k]
                    if ft in _ONES and _ONES[ft] < 10:
                        frac_digits.append(str(_ONES[ft]))
                        k += 1
                    elif re.fullmatch(r"\d+", ft):
                        frac_digits.append(ft)
                        k += 1
                    else:
                        break
                if frac_digits:
                    val_str = f"{'-' if is_neg else ''}{num_val}.{''.join(frac_digits)}"
                    out.append(val_str)
                    i = k
                    continue
            out.append(f"{'-' if is_neg else ''}{num_val}")
            i = next_i
            continue

        if is_neg and re.fullmatch(r"\d+(?:\.\d+)?", tok):
            out.append(f"-{tok}")
            i += 1
            continue

        out.append(tok)
        i += 1

    return re.sub(r"\s+", " ", " ".join(out)).strip()


def normalize_math_phrase(text: str) -> str:
    """Normalize spoken/OCR educational phrases for consistent comparison."""
    s = normalize_spoken_numbers(text)
    s = s.replace("metres", "meters")
    s = s.replace("²", "2").replace("³", "3")
    # Separate concatenated OCR digits+letters only when followed by >=2 letters (e.g. '5seconds' -> '5 seconds', not '6t2')
    s = re.sub(r"(\d)([a-zA-Z]{2,})", r"\1 \2", s)
    # Fix common STT artifact where 'second' is transcribed as '2nd'
    s = re.sub(r"\bper\s+2\s*nd\b", "per second", s)
    s = re.sub(r"\b2\s*nd\s+squared\b", "second squared", s)
    s = s.replace("m/s2", " m/s2 ").replace("m/s^2", " m/s2 ")
    s = re.sub(r"\bmeters?\s+per\s+second\s+squared\b", " m/s2 ", s)
    s = re.sub(r"\bmeters?\s+per\s+second\b", " m/s ", s)
    s = re.sub(r"\bseconds?\b", " s ", s)
    s = re.sub(r"\bsec\b", " s ", s)
    s = re.sub(r"\s*=\s*", " = ", s)
    s = re.sub(r"\s*-\s*", " - ", s)
    s = re.sub(r"[.,;:!?]+$", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def extract_numbers(text: str) -> List[float]:
    """Extract physical/mathematical numeric values (including spoken number words)."""
    cleaned = normalize_spoken_numbers(text)
    cleaned = cleaned.replace("m/s²", "m/s_sq").replace("m/s^2", "m/s_sq").replace("m/s2", "m/s_sq")
    cleaned = re.sub(r"\bper\s+2\s*nd\b", "per second", cleaned)
    nums: List[float] = []
    for m in re.finditer(r"[-+]?\d+(?:\.\d+)?", cleaned):
        try:
            nums.append(float(m.group(0)))
        except ValueError:
            continue
    return nums


def _proportional_span_box(
    line_text: str,
    line_bbox: BoundingBox,
    char_start: int,
    char_end: int,
) -> Tuple[int, int, int, int]:
    """Compute a tight sub-bounding-box for [char_start:char_end] inside line_text."""
    weights = [_CHAR_WEIGHTS.get(ch, 1.0) for ch in line_text]
    total_w = max(sum(weights), 1.0)
    prefix_w = sum(weights[:char_start])
    span_w = sum(weights[char_start:char_end])

    sub_x = line_bbox.x + int(round((prefix_w / total_w) * line_bbox.width))
    sub_w = max(16, int(round((span_w / total_w) * line_bbox.width)))
    sub_x = max(line_bbox.x, min(sub_x, line_bbox.x2 - 8))
    sub_w = min(sub_w, line_bbox.x2 - sub_x)
    return sub_x, line_bbox.y, max(12, sub_w), line_bbox.height


def _find_phrase_span_in_line(line_text: str, query_text: str) -> Optional[Tuple[int, int]]:
    """Locate the character span [start, end) of query_text inside line_text."""
    low_line = line_text.lower()
    low_q = query_text.lower().strip()
    if low_q and low_q in low_line:
        idx = low_line.index(low_q)
        return idx, idx + len(low_q)

    # Whitespace-insensitive match with superscript normalization (²->2, ³->3)
    # Maps each compact character back to its original index in line_text.
    compact_chars: List[str] = []
    compact_to_orig: List[int] = []
    for orig_i, ch in enumerate(low_line):
        if ch.isspace():
            continue
        mapped = "2" if ch == "²" else ("3" if ch == "³" else ch)
        compact_chars.append(mapped)
        compact_to_orig.append(orig_i)
    compact_line = "".join(compact_chars)
    compact_q = re.sub(r"\s+", "", low_q).replace("²", "2").replace("³", "3").rstrip(".")
    if compact_q and len(compact_q) >= 2 and compact_q in compact_line:
        c_start = compact_line.index(compact_q)
        c_end = c_start + len(compact_q) - 1
        return compact_to_orig[c_start], compact_to_orig[c_end] + 1

    # Only fall back to single-number+unit span when query is a simple value (not an equation)
    if "=" not in query_text:
        q_nums = extract_numbers(query_text)
        if q_nums:
            num_val = q_nums[0]
            num_str = str(int(num_val)) if num_val.is_integer() else str(num_val)
            pattern = re.compile(
                rf"(?<![\d.]){re.escape(num_str)}(?:\.0+)?(?:\s*(?:metres?|meters?|m/s²|m/s\^?2|m/s|km/h|seconds?|sec|s|kg|m)(?:\s+per\s+second(?:\s+squared)?)?)?",
                re.IGNORECASE,
            )
            m = pattern.search(line_text)
            if m:
                return m.start(), m.end()
    return None


def match_highlight_target(
    query_content: str,
    query_target: Optional[str],
    elements: List[OCRTextElement],
    min_confidence: float = 0.65,
) -> Optional[Tuple[int, int, int, int]]:
    """Match a spoken/planned highlight target to the exact OCR sub-bounding-box.

    Returns (x, y, width, height) in original image coordinates, or None if
    confidence is low or ambiguous.
    """
    queries = [q.strip() for q in (query_content, query_target or "") if q and q.strip()]
    if not queries or not elements:
        return None

    # Direct OCR element ID match if query_target is an exact element ID (e.g. 'ocr_010')
    if query_target:
        for elem in elements:
            if elem.id == query_target.strip():
                # Verify numeric consistency before accepting direct ID match
                q_nums = extract_numbers(query_content)
                e_nums = extract_numbers(elem.text)
                if not q_nums or all(any(abs(qn - en) < 1e-6 for en in e_nums) for qn in q_nums):
                    return (elem.bbox.x, elem.bbox.y, elem.bbox.width, elem.bbox.height)

    primary_query = queries[0]
    norm_queries = [normalize_math_phrase(q) for q in queries]
    query_nums = extract_numbers(primary_query) or extract_numbers(" ".join(queries))

    candidates: List[Tuple[float, Tuple[int, int, int, int], str]] = []

    for elem in elements:
        elem_nums = extract_numbers(elem.text)
        # Hard rule: if query specifies a numeric value, reject OCR elements that lack it
        if query_nums:
            if not all(any(abs(qn - en) < 1e-6 for en in elem_nums) for qn in query_nums):
                continue

        norm_elem = normalize_math_phrase(elem.text)
        best_elem_score = 0.0
        result_box = (elem.bbox.x, elem.bbox.y, elem.bbox.width, elem.bbox.height)

        for q_raw, q_norm in zip(queries, norm_queries):
            if not q_norm:
                continue
            if q_norm == norm_elem:
                best_elem_score = max(best_elem_score, 1.0)
            elif q_norm in norm_elem:
                # Prefer tightest match; if elem is a full sentence line, refine to substring box
                span = _find_phrase_span_in_line(elem.text, q_raw)
                if span is not None:
                    result_box = _proportional_span_box(elem.text, elem.bbox, span[0], span[1])
                    best_elem_score = max(best_elem_score, 0.92)
                else:
                    # Only allow whole-element match if element is already short/tight
                    ratio = len(q_norm) / max(len(norm_elem), 1)
                    if ratio >= 0.5:
                        best_elem_score = max(best_elem_score, 0.7 + 0.25 * ratio)
            else:
                q_tokens = set(q_norm.split())
                e_tokens = set(norm_elem.split())
                if q_tokens and e_tokens:
                    overlap = len(q_tokens & e_tokens) / len(q_tokens)
                    if overlap >= 0.65 and (not query_nums or elem.element_type == "number"):
                        best_elem_score = max(best_elem_score, 0.65 * overlap)

        if best_elem_score >= min_confidence:
            # Slightly prefer tighter sub-elements over full lines when scores are close
            tie_bonus = 0.03 if elem.element_type == "number" else 0.0
            candidates.append((best_elem_score + tie_bonus, result_box, elem.text))

    if not candidates:
        logger.warning(
            "Uncertain highlight target '%s' (nums=%s): no confident OCR match found; skipping highlight.",
            primary_query,
            query_nums,
        )
        return None

    candidates.sort(key=lambda item: item[0], reverse=True)
    top_score, top_box, top_text = candidates[0]

    # Check for genuine ambiguity between two distinct non-overlapping locations
    if len(candidates) > 1:
        second_score, second_box, second_text = candidates[1]
        if abs(top_score - second_score) < 0.02 and abs(top_box[0] - second_box[0]) > 40 and abs(top_box[1] - second_box[1]) > 20:
            # If both boxes have exact same text, it's ambiguous
            if normalize_math_phrase(top_text) == normalize_math_phrase(second_text):
                logger.warning(
                    "Ambiguous highlight target '%s' matched multiple distinct OCR locations; skipping highlight.",
                    primary_query,
                )
                return None

    return top_box
