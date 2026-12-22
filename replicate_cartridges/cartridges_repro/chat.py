"""Token formatting shared by data generation, teacher scoring, training and evaluation.

Teacher (in-context):  BOS <sys: description + chunk> <user: q> <assistant header> answer <eot>
Student (cartridge):   [cartridge, which starts with BOS] <user: q> <assistant header> answer <eot>

The answer tokens are identical in both, so position t of the teacher's answer span lines up
with position t of the student's.
"""
from __future__ import annotations

# Llama 3.x templates insert today's date into the system header; pin it so that synthesis,
# teacher scoring, training and evaluation all see identical prompts regardless of run date.
CHAT_KWARGS = {"date_string": "26 Jul 2024"}


def teacher_prefix_ids(tok, system: str, user: str) -> list[int]:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    return list(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, **CHAT_KWARGS))


def student_prefix_ids(tok, user: str) -> list[int]:
    msgs = [{"role": "user", "content": user}]
    ids = list(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, **CHAT_KWARGS))
    if tok.bos_token_id is not None and ids and ids[0] == tok.bos_token_id:
        ids = ids[1:]  # the cartridge already starts with BOS
    return ids


def answer_ids(tok, answer: str) -> list[int]:
    eot = tok.convert_tokens_to_ids("<|eot_id|>")
    if eot is None or eot == tok.unk_token_id:
        eot = tok.eos_token_id
    return tok(answer, add_special_tokens=False)["input_ids"] + [eot]


def stop_token_ids(tok) -> set[int]:
    ids = {tok.eos_token_id}
    for t in ("<|eot_id|>", "<|end_of_text|>"):
        i = tok.convert_tokens_to_ids(t)
        if i is not None and i != tok.unk_token_id:
            ids.add(i)
    return ids
