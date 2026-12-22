"""LongHealth (Adams et al. 2024) corpus + questions, set up as in paper Appendix D.2:
the context is a panel of n=10 patients (~100k tokens), queried with multiple-choice questions."""
from __future__ import annotations

import difflib
import json
import re

URL = "https://raw.githubusercontent.com/kbressem/LongHealth/main/data/benchmark_v5.json"


def patient_header(pid: str, p: dict) -> str:
    return f"ID {pid}, Name: {p['name']}, Birthday: {p['birthday']}, Diagnosis: {p['diagnosis']}"


def build_corpus(bench: dict, patient_ids: list[str]) -> str:
    parts = []
    for pid in patient_ids:
        p = bench[pid]
        texts = "\n\n".join(f"<{k}>\n{v}\n</{k}>" for k, v in p["texts"].items())
        parts.append(f"<patient>\n{patient_header(pid, p)}\n\n{texts}\n</patient>")
    return "\n\n".join(parts)


def description(n_patients: int) -> str:
    return (f"Below is a section of a patient's medical record. It is part of a larger corpus of "
            f"medical records for {n_patients} different patients.")


OPTION_KEYS = ["answer_a", "answer_b", "answer_c", "answer_d", "answer_e"]


def question_prompt(pid: str, p: dict, q: dict) -> str:
    options = "\n".join(q[k] for k in OPTION_KEYS)
    return (
        f"Please answer the question below about the following patient: {patient_header(pid, p)}\n"
        f"<question>\n{q['question']}\n</question>\n"
        f"<options>\n{options}\n</options>\n"
        "You should first think step by step. Then give your final answer exactly as it appears in the options. "
        "Your output should be in the following format:\n"
        "<thinking> {{YOUR_THOUGHT_PROCESS}} </thinking>\n\n<answer>\n{YOUR_ANSWER}\n</answer>"
    )


def build_questions(bench: dict, patient_ids: list[str]) -> list[dict]:
    rows = []
    for pid in patient_ids:
        p = bench[pid]
        for q in p["questions"]:
            rows.append({"patient": pid, "no": q["No"], "prompt": question_prompt(pid, p, q),
                         "options": [q[k] for k in OPTION_KEYS], "correct": q["correct"]})
    return rows


def grade(response: str, options: list[str], correct: str) -> tuple[bool, str | None]:
    """Extract <answer>…</answer> and map it to the closest option."""
    m = re.findall(r"<answer>(.*?)(?:</answer>|$)", response, flags=re.S)
    if not m:
        return False, None
    ans = m[-1].strip().lower()
    if not ans:
        return False, None
    best = max(options, key=lambda o: difflib.SequenceMatcher(None, ans, o.strip().lower()).ratio())
    return best.strip() == correct.strip(), best


def load(path: str) -> dict:
    with open(path) as f:
        return json.load(f)
