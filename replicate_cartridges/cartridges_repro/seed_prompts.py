"""The five generic seed-prompt types from paper Appendix C.1 (structuring, summarization,
question, use case, creative), plus the single generic prompt used in the seed-prompt ablation."""
import random

SINGLE_SEED_PROMPT = (
    "Please generate a single chat message to begin a conversation about the information in the corpus. "
    "Ask a question about the corpus or make a request."
)


def structuring_seed_prompt(rng: random.Random) -> str:
    fmt = rng.choice(["JSON", "YAML", "TOML", "INI", "XML", "plain text"])
    example = (
        "Can you structure the information in {{subsection}} of {{document}} related to {{something specific}} "
        f"in the following format: {fmt}? "
        "Be sure to include precise information like any dates, times, names, and numerical values.'"
    )
    return (
        f"Please generate a single chat message instructing an LLM to structure the information in {fmt}. "
        "Output only the chat message itself and absolutely nothing else. "
        "Make sure it is clear what section and document you are asking about. "
        f"The message can follow the following template, filling in details from the corpus: \n\n'{example}'"
    )


def summarization_seed_prompt(rng: random.Random) -> str:
    return rng.choice([
        "Please generate a single chat message instructing an LLM to summarize part of the corpus. "
        "Make sure the instruction is very explicit about the section of the corpus that you want to summarize. "
        "Include details (ids, names, titles, dates, etc.) that make it clear what you are asking about. ",
        "Please generate a single chat message instructing an LLM to summarize a section. "
        "Make sure the instruction is explicit about the section that should be summarized and the document it is from.",
    ])


def question_seed_prompt(rng: random.Random) -> str:
    return rng.choice([
        "Generate a question for an LLM that will test its knowledge of the information in the corpus above. "
        "In your question be sure to include details (ids, names, titles, dates, etc.) that make it clear what you are asking about. "
        "Output only a single question. Do NOT include any other text or explanation other than the question.",
        "Generate a message for an LLM that will test its knowledge of the information in the corpus above."
        "Be sure to include details (ids, names, titles, dates, etc.) in the question so that it can be answered without access to the corpus (i.e. closed-book setting). "
        "Output only a single question. Do NOT include any other text or explanation other than the question.",
        "You are helping to quiz a user about the information in the corpus. "
        "Please generate a question about the subsection of the corpus above. "
        "Be sure to include details (ids, names, titles, dates, etc.) in the question to make it clear what you are asking about. "
        "Answer only with the question, do not include any other text.",
    ])


def use_case_seed_prompt(rng: random.Random) -> str:
    return (
        "You are working to train a language model on the information in the following corpus. "
        "Your primary goal is to think about practical, real-world tasks or applications that someone could achieve using the knowledge contained within this corpus. "
        "Consider how a user might want to apply this information, not just recall it. "
        "After considering potential use cases, your task will be to generate a sample question that reflects one of these downstream applications. "
        "This question/instruction/task should be something a user, who has access to this corpus, might ask when trying to accomplish their specific goal. "
        "Output only a single question. Do NOT include any other text or explanation other than the question."
    )


def creative_seed_prompt(rng: random.Random) -> str:
    return (
        "You are having a creative conversation inspired by the information in the corpus. "
        "Please generate a question for your conversation partner to start off the discussion. "
        "Answer only with the question, do not include any other text."
    )


SEED_PROMPTS = {
    "structuring": structuring_seed_prompt,
    "summarization": summarization_seed_prompt,
    "question": question_seed_prompt,
    "use_case": use_case_seed_prompt,
    "creative": creative_seed_prompt,
}


def sample_seed_prompt(rng: random.Random, mode: str = "diverse") -> tuple[str, str]:
    if mode == "single":
        return "single", SINGLE_SEED_PROMPT
    name = rng.choice(list(SEED_PROMPTS))
    return name, SEED_PROMPTS[name](rng)
