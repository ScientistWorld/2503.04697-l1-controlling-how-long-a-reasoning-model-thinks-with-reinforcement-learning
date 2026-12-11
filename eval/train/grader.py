"""Math answer grading for the visible development slice.

Answer extraction and equivalence follow the paper's own reward code (the DeepScaleR / L1
`math_reward` + `utils` modules, MIT licence, copyright cmu-l3 / agentica): the solution is
the text after the first `</think>` (the whole text if there is none), the answer is the
content of its last `\\boxed{}`, and it is correct if it matches any gold answer under the
MATH-style string normalisation or under sympy simplification.

Hardening relative to the original: sympy is only tried on short answers and every sympy
call runs under a wall-clock alarm, so a hostile answer string cannot stall the evaluator.
(The alarm only guards the evaluator; it never touches a method's generations.)
"""

from __future__ import annotations

import re
import signal
from functools import lru_cache
from typing import Optional

THINK_END = "</think>"
MAX_SYMPY_ANSWER_CHARS = 120
SYMPY_TIMEOUT_S = 3


# ---------------------------------------------------------------- extraction
def last_boxed_only_string(string: str) -> Optional[str]:
    idx = string.rfind("\\boxed")
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None
    i = idx
    right_brace_idx = None
    depth = 0
    while i < len(string):
        if string[i] == "{":
            depth += 1
        if string[i] == "}":
            depth -= 1
            if depth == 0:
                right_brace_idx = i
                break
        i += 1
    if right_brace_idx is None:
        return None
    return string[idx:right_brace_idx + 1]


def remove_boxed(s: Optional[str]) -> Optional[str]:
    if s is None:
        return None
    for left in ("\\boxed{", "\\fbox{"):
        if s.startswith(left) and s.endswith("}"):
            return s[len(left):-1]
    return None


def extract_answer(response: str) -> Optional[str]:
    """Final answer of a response: last \\boxed{} after the first </think> (if any)."""
    solution = response.split(THINK_END, 1)[1] if THINK_END in response else response
    if "\\boxed" not in solution and "\\fbox" not in solution:
        return None
    ans = remove_boxed(last_boxed_only_string(solution))
    if ans is None:
        return None
    return ans.strip()


# ------------------------------------------------- MATH-style normalisation
def _fix_fracs(string):
    substrs = string.split("\\frac")
    new_str = substrs[0]
    if len(substrs) > 1:
        substrs = substrs[1:]
        for substr in substrs:
            new_str += "\\frac"
            if len(substr) > 0 and substr[0] == "{":
                new_str += substr
            else:
                try:
                    assert len(substr) >= 2
                except AssertionError:
                    return string
                a = substr[0]
                b = substr[1]
                if b != "{":
                    if len(substr) > 2:
                        new_str += "{" + a + "}{" + b + "}" + substr[2:]
                    else:
                        new_str += "{" + a + "}{" + b + "}"
                else:
                    if len(substr) > 2:
                        new_str += "{" + a + "}" + b + substr[2:]
                    else:
                        new_str += "{" + a + "}" + b
    return new_str


def _fix_a_slash_b(string):
    if len(string.split("/")) != 2:
        return string
    a, b = string.split("/")
    try:
        a = int(a)
        b = int(b)
        assert string == "{}/{}".format(a, b)
        return "\\frac{" + str(a) + "}{" + str(b) + "}"
    except (AssertionError, ValueError):
        return string


def _remove_right_units(string):
    if "\\text{ " in string:
        splits = string.split("\\text{ ")
        assert len(splits) == 2
        return splits[0]
    return string


def _fix_sqrt(string):
    if "\\sqrt" not in string:
        return string
    splits = string.split("\\sqrt")
    new_string = splits[0]
    for split in splits[1:]:
        if len(split) > 0 and split[0] != "{":
            a = split[0]
            new_substr = "\\sqrt{" + a + "}" + split[1:]
        else:
            new_substr = "\\sqrt" + split
        new_string += new_substr
    return new_string


def _strip_string(string):
    string = string.replace("\n", "")
    string = string.replace("\\!", "")
    string = string.replace("\\\\", "\\")
    string = string.replace("tfrac", "frac")
    string = string.replace("dfrac", "frac")
    string = string.replace("\\left", "")
    string = string.replace("\\right", "")
    string = string.replace("^{\\circ}", "")
    string = string.replace("^\\circ", "")
    string = string.replace("\\$", "")
    string = _remove_right_units(string)
    string = string.replace("\\%", "")
    string = string.replace(" .", " 0.")
    string = string.replace("{.", "{0.")
    if len(string) == 0:
        return string
    if string[0] == ".":
        string = "0" + string
    if len(string.split("=")) == 2:
        if len(string.split("=")[0]) <= 2:
            string = string.split("=")[1]
    string = _fix_sqrt(string)
    string = string.replace(" ", "")
    string = _fix_fracs(string)
    if string == "0.5":
        string = "\\frac{1}{2}"
    string = _fix_a_slash_b(string)
    return string


def mathd_normalize_answer(answer: Optional[str]) -> Optional[str]:
    if answer is None:
        return None
    answer = answer.strip()
    try:
        m = re.search("^\\\\text\\{(?P<text>.+?)\\}$", answer)
        if m is not None:
            answer = m.group("text").strip()
        return _strip_string(answer)
    except Exception:
        return answer


# ------------------------------------------------------- sympy equivalence
BAD_SUBSTRINGS = ["^{", "^("]
BAD_REGEXES = ["\\^[0-9]+\\^", "\\^[0-9][0-9]+"]
TUPLE_CHARS = "()[]"


class _Timeout(Exception):
    pass


def _alarm_handler(signum, frame):  # pragma: no cover - signal path
    raise _Timeout()


def _sympy_parse(expr: str):
    from sympy.parsing import sympy_parser
    py_expr = expr.replace("^", "**")
    return sympy_parser.parse_expr(
        py_expr,
        transformations=(sympy_parser.standard_transformations
                         + (sympy_parser.implicit_multiplication_application,)),
    )


def _parse_latex(expr: str) -> str:
    from pylatexenc import latex2text
    expr = expr.replace("\\tfrac", "\\frac").replace("\\dfrac", "\\frac").replace("\\frac", " \\frac")
    expr = latex2text.LatexNodes2Text().latex_to_text(expr)
    for a, b in (("√", "sqrt"), ("π", "pi"), ("∞", "inf"), ("∪", "U"), ("·", "*"), ("×", "*")):
        expr = expr.replace(a, b)
    return expr.strip()


def _is_float(num: str) -> bool:
    try:
        float(num)
        return True
    except ValueError:
        return False


def _is_int(x: float) -> bool:
    try:
        return abs(x - int(round(x))) <= 1e-7
    except Exception:
        return False


def _is_frac(expr: str) -> bool:
    return bool(re.search(r"^-?[0-9]+.?/0*[1-9][0-9]*.?$", expr))


def _strip_properly_formatted_commas(expr: str):
    p1 = re.compile(r"(\d)(,)(\d\d\d)($|\D)")
    while True:
        next_expr = p1.sub("\\1\\3\\4", expr)
        if next_expr == expr:
            break
        expr = next_expr
    return next_expr


def _str_is_int(x: str) -> bool:
    try:
        x = _strip_properly_formatted_commas(x)
        x = float(x)
        return abs(x - int(round(x))) <= 1e-7
    except Exception:
        return False


def _str_to_int(x: str) -> int:
    return int(float(x.replace(",", "")))


def _inject_implicit_mixed_number(step: str):
    return re.compile("([0-9]) +([0-9])").sub("\\1+\\2", step)


def _normalize(expr: Optional[str]) -> Optional[str]:
    if expr is None:
        return None
    m = re.search("^\\\\text\\{(?P<text>.+?)\\}$", expr)
    if m is not None:
        expr = m.group("text")
    expr = expr.replace("\\%", "%").replace("\\$", "$").replace("$", "").replace("%", "")
    expr = expr.replace(" or ", " , ").replace(" and ", " , ")
    expr = expr.replace("million", "*10^6").replace("billion", "*10^9").replace("trillion", "*10^12")
    for unit in ["degree", "cm", "centimeter", "meter", "mile", "second", "minute", "hour", "day",
                 "week", "month", "year", "foot", "feet", "inch", "yard"]:
        expr = re.sub(f"{unit}(es)?(s)? *(\\^[0-9]+)?", "", expr)
    expr = re.sub("\\^ *\\\\circ", "", expr)
    if len(expr) > 0 and expr[0] == "{" and expr[-1] == "}":
        expr = expr[1:-1]
    expr = re.sub(",\\\\! *", "", expr)
    if _is_float(expr) and _is_int(float(expr)):
        expr = str(int(round(float(expr))))
    if "\\" in expr:
        try:
            expr = _parse_latex(expr)
        except Exception:
            pass
    expr = re.sub("- *", "-", expr)
    expr = _inject_implicit_mixed_number(expr)
    expr = expr.replace(" ", "").replace("{", "").replace("}", "")
    expr = expr.lower()
    if _str_is_int(expr):
        expr = str(_str_to_int(expr))
    return expr


def _should_allow_eval(expr: str) -> bool:
    letters = set(x for x in expr.replace("sqrt", "").replace("frac", "") if x.isalpha())
    if len(letters) > 2:
        return False
    if any(b in expr for b in BAD_SUBSTRINGS):
        return False
    if any(re.search(b, expr) is not None for b in BAD_REGEXES):
        return False
    return True


def _are_equal_under_sympy(gt: str, given: str) -> bool:
    expr = f"({gt})-({given})"
    if not _should_allow_eval(expr):
        return False
    import sympy
    old = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(SYMPY_TIMEOUT_S)
    try:
        return sympy.simplify(_sympy_parse(expr)) == 0
    except BaseException as exc:  # noqa: BLE001 - parse errors, timeouts, recursion
        if isinstance(exc, KeyboardInterrupt):
            raise
        return False
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def _split_tuple(expr: str):
    expr = _strip_properly_formatted_commas(expr)
    if len(expr) == 0:
        return []
    if (len(expr) > 2 and expr[0] in TUPLE_CHARS and expr[-1] in TUPLE_CHARS
            and all(ch not in expr[1:-1] for ch in TUPLE_CHARS)):
        return [e.strip() for e in expr[1:-1].split(",")]
    return [expr]


def grade_answer_sympy(given_answer: str, ground_truth: str) -> bool:
    gt = _normalize(ground_truth)
    given = _normalize(given_answer)
    if gt is None or given is None:
        return False
    if gt == given:
        return True
    if len(given) == 0 or len(given_answer) > MAX_SYMPY_ANSWER_CHARS:
        return False
    gt_elems = _split_tuple(gt)
    given_elems = _split_tuple(given)
    if len(gt_elems) > 1 and (gt[0] != given[0] or gt[-1] != given[-1]):
        return False
    if len(gt_elems) != len(given_elems):
        return False
    for g, a in zip(gt_elems, given_elems):
        if _is_frac(g) and _is_frac(a):
            ok = g == a
        elif _str_is_int(g) != _str_is_int(a):
            ok = False
        else:
            ok = _are_equal_under_sympy(g, a)
        if not ok:
            return False
    return True


def grade_answer_mathd(given_answer: str, ground_truth: str) -> bool:
    return mathd_normalize_answer(ground_truth) == mathd_normalize_answer(given_answer)


@lru_cache(maxsize=200_000)
def _grade_one(answer: str, gold: str) -> bool:
    if "\\boxed" in gold:
        gold = remove_boxed(last_boxed_only_string(gold)) or gold
    try:
        if grade_answer_mathd(answer, gold):
            return True
    except Exception:
        pass
    try:
        return grade_answer_sympy(answer, gold)
    except Exception:
        return False


def is_correct(answer: Optional[str], golds: list[str]) -> bool:
    if answer is None or answer == "":
        return False
    return any(_grade_one(answer, str(g)) for g in golds)
