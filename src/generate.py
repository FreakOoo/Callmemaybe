"""The constrained decoding loop."""

from typing import Any, Optional, Protocol, Sequence

import numpy as np

from .grammar import (
    S_END, Element, SeqState, guest_list, walk_through, inevitable_text,
    reached_the_end, fresh_start,
)

MAX_TOKENS = 256

ELEMENT_BUDGET = {"number": 16, "integer": 16, "string": 128}

MaskCache = dict[SeqState, list[int]]


class GenerationError(Exception):
    """Raised when the constrained generation can not finish."""


class LanguageModel(Protocol):
    """The part of ``Small_LLM_Model`` this project relies on."""

    def get_logits_from_input_ids(self, input_ids: list[int]) -> list[float]:
        """Return the logits of the next token."""

    def encode(self, text: str) -> Any:
        """Return the token ids of ``text`` as a 2-D tensor."""


def text_to_ids(model: LanguageModel, text: str) -> list[int]:
    """Encode ``text`` into a flat list of token ids."""
    ids: list[int] = model.encode(text).tolist()[0]
    return ids


def pick_winner(logits: Sequence[float], allowed: list[int]) -> int:
    """Return the best token among ``allowed``.

    Every other logit is set to -inf, so it can never be selected.
    """
    scores = np.full(len(logits), -np.inf)
    scores[allowed] = np.asarray(logits)[allowed]
    return int(np.argmax(scores))


def closers(
    seq: Sequence[Element],
    state: SeqState,
    allowed: list[int],
    token_texts: Sequence[Optional[str]],
) -> list[int]:
    """Keep the allowed tokens that finish the current element.

    A number ends when the next element starts; a string ends at its
    closing quote, which accepts nothing more.
    """
    ending: list[int] = []
    for token_id in allowed:
        new_state = walk_through(seq, state, token_texts[token_id] or "")
        if new_state is None:
            continue
        closed = (
            seq[state[0]][0] == "string"
            and new_state == (state[0], S_END)
        )
        finished = reached_the_end(seq, new_state)
        if new_state[0] > state[0] or closed or finished:
            ending.append(token_id)
    return ending


def generate_constrained(
    model: LanguageModel,
    input_ids: list[int],
    seq: Sequence[Element],
    token_texts: Sequence[Optional[str]],
    cache: MaskCache,
) -> str:
    """Generate the one text that ``seq`` accepts, guided by the model.

    ``input_ids`` is extended in place with every token produced.
    ``cache`` remembers the allowed tokens of each grammar state, so the
    full vocabulary is scanned once per state, not once per token.

    Each element may take ``ELEMENT_BUDGET`` model tokens, after which
    only tokens that end it are allowed (small models can ramble on).
    A trailing space of forced text is left to the model, because
    encoded alone it is not the token the tokenizer normally produces.
    """
    state = fresh_start(seq)
    pieces: list[str] = []
    steps = 0
    spent = 0
    current = 0
    while not reached_the_end(seq, state):
        if state[0] != current:
            current, spent = state[0], 0
        forced = inevitable_text(seq, state).rstrip(" ")
        if forced:
            input_ids.extend(text_to_ids(model, forced))
            pieces.append(forced)
            new_state = walk_through(seq, state, forced)
        else:
            steps += 1
            if steps > MAX_TOKENS:
                raise GenerationError("generation did not terminate")
            if state not in cache:
                cache[state] = guest_list(seq, state, token_texts)
            allowed = cache[state]
            if not allowed:
                raise GenerationError("no valid token to continue with")
            spent += 1
            if spent > ELEMENT_BUDGET.get(str(seq[current][0]), MAX_TOKENS):
                allowed = closers(seq, state, allowed, token_texts) \
                    or allowed
            logits = model.get_logits_from_input_ids(input_ids)
            best = pick_winner(logits, allowed)
            text = token_texts[best] or ""
            input_ids.append(best)
            pieces.append(text)
            new_state = walk_through(seq, state, text)
        if new_state is None:
            raise GenerationError("generated text left the grammar")
        state = new_state
    return "".join(pieces)
