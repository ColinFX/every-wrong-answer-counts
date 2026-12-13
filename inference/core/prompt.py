"""MCQ prompt construction and option-letter token resolution.

Base models get a raw prompt (with BOS). Instruct / reasoning models get their chat template with
the generation prompt, left open, followed by the answer prefix; thinking is switched off where the
template allows it. Either way the prompt ends on the ``(`` of "The answer is (" and the next-token
distribution is read there.

Each option letter is mapped to every vocabulary token that decodes to that bare letter ("A",
" A", "▁A", ...). The log-probability of an option is the logsumexp of the full-vocabulary
log-softmax over its token set, so the sum over options is the total probability mass on option
letters, and 1 minus that mass is what leaked onto other tokens.
"""

from __future__ import annotations

OPTION_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DEFAULT_PREFIX = "The answer is ("


def build_prompt(question: str, options: list[str], prefix: str = DEFAULT_PREFIX) -> str:
    """The MCQ body followed by ``prefix`` (pass ``prefix=""`` for the body alone)."""
    lines = [f"{OPTION_LETTERS[k]}. {opt}" for k, opt in enumerate(options)]
    return (f"Question: {question}\n\nOptions:\n" + "\n".join(lines)
            + "\n\nRespond with the letter of the correct option.\n" + prefix)


def build_chat_text(tokenizer, body: str, close_think: bool = False,
                    strip_gemma4_thought: bool = True) -> str:
    """Chat-formatted ``body`` up to the start of the assistant turn. The turn is left open, so no
    end-of-turn token follows the answer prefix."""
    msg = [{"role": "user", "content": body}]
    try:
        text = tokenizer.apply_chat_template(msg, add_generation_prompt=True, tokenize=False,
                                             enable_thinking=False)
    except TypeError:                       # template has no enable_thinking switch
        text = tokenizer.apply_chat_template(msg, add_generation_prompt=True, tokenize=False)
    if close_think and text.count("<think>") > text.count("</think>"):
        text = text + "</think>\n\n"        # template opens a reasoning block: close it
    t = text.rstrip()
    if t.endswith("<|start|>assistant"):
        # harmony format: route the prefix into the final channel, skipping the analysis channel
        text = t + "<|channel|>final<|message|>"
    elif strip_gemma4_thought and t.endswith("<|channel>thought\n<channel|>"):
        # Gemma-4 opens an empty thought channel. Whether dropping it helps depends on the model,
        # so the HF backend probes both and passes the better choice here.
        text = t[: -len("<|channel>thought\n<channel|>")]
    return text


def build_input_ids(tokenizer, question: str, options: list[str], prefix: str, use_chat: bool,
                    close_think: bool = False, strip_gemma4_thought: bool = True):
    """Return ``(input_ids, prompt_str, add_special)``. The last token is the ``(`` of the prefix,
    so ``logits[-1]`` predicts the option letter."""
    body = build_prompt(question, options, prefix="")
    if use_chat:        # the template already contains BOS
        prompt_str = build_chat_text(tokenizer, body, close_think, strip_gemma4_thought) + prefix
        add_special = False
    else:
        prompt_str = body + prefix
        add_special = True
    ids = tokenizer.encode(prompt_str, add_special_tokens=add_special)
    return ids, prompt_str, add_special


def letter_token_ids(tokenizer) -> dict[str, set[int]]:
    """Option letter -> set of token ids that decode to exactly that letter (one vocabulary pass,
    cached on the tokenizer)."""
    cache = getattr(tokenizer, "_letter_ids", None)
    if cache is not None:
        return cache
    letters = set(OPTION_LETTERS)
    out: dict[str, set[int]] = {L: set() for L in OPTION_LETTERS}
    # clean_up_tokenization_spaces=False keeps single-token decoding deterministic across platforms
    decoded = tokenizer.batch_decode([[i] for i in range(len(tokenizer))],
                                     clean_up_tokenization_spaces=False)
    for tid, s in enumerate(decoded):
        ss = s.strip()
        if len(ss) == 1 and ss in letters:
            out[ss].add(tid)
    tokenizer._letter_ids = out
    return out


def resolution_self_check(tokenizer, letter_ids: dict[str, set[int]], use_chat: bool,
                          prefix: str = DEFAULT_PREFIX, n_letters: int = 10,
                          close_think: bool = False) -> None:
    """Startup check of the extraction. Raises if an option letter has no token, if the prompt does
    not end on a ``(`` token, or if appending "A" does not extend the prompt by exactly one token.
    The in-context "A" token is added to the letter set if the vocabulary scan missed it."""
    for k in range(min(n_letters, len(OPTION_LETTERS))):
        L = OPTION_LETTERS[k]
        if not letter_ids[L]:
            raise RuntimeError(f"option letter {L!r}: no vocabulary token decodes to it")
    ids, prompt_str, add_special = build_input_ids(tokenizer, "What is 2 + 2?", ["3", "4", "5", "6"],
                                                   prefix, use_chat, close_think)
    if "(" not in tokenizer.decode([ids[-1]]):
        raise RuntimeError(f"prompt does not end on a '(' token; last token decodes to "
                           f"{tokenizer.decode([ids[-1]])!r}")
    full = tokenizer.encode(prompt_str + "A", add_special_tokens=add_special)
    if not (len(full) > len(ids) and full[: len(ids)] == ids):
        raise RuntimeError("prompt + 'A' does not extend the prompt by one token (the letter merged "
                           "with the prefix), so the read position is unreliable")
    nxt = full[len(ids)]
    if nxt not in letter_ids["A"]:
        letter_ids["A"].add(nxt)
        print(f"[warn] in-context 'A' token {nxt} ({tokenizer.decode([nxt])!r}) was not found by "
              f"the vocabulary scan; added", flush=True)
