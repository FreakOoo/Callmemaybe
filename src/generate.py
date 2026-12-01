"""The loop where the model writes one token at a time, inside the rules."""

from typing import Any, Optional, Protocol, Sequence

import numpy as np

from .grammar import (
    Element, SeqState, fresh_start, guest_list, inevitable_text,
    reached_the_end, walk_through,
)

MAX_TOKENS = 256

MaskCache = dict[SeqState, list[int]]


class GenerationError(Exception):
    """The model could not be guided to a complete, valid answer."""


class LanguageModel(Protocol):
    """The two things we need from ``Small_LLM_Model``."""

    def get_logits_from_input_ids(self, input_ids: list[int]) -> list[float]:
        """Score every token as a candidate for what comes next."""

    def encode(self, text: str) -> Any:
        """Turn text into token ids (as a 2-D tensor)."""


def text_to_ids(model: LanguageModel, text: str) -> list[int]:
    """Turn text into a plain list of token ids."""
    ids: list[int] = model.encode(text).tolist()[0]
    return ids


def pick_winner(logits: Sequence[float], allowed: list[int]) -> int:
    """The best-scoring token among the allowed ones.

    Everyone else gets -inf, so they can never win.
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
    """Of the allowed tokens, the ones that finish the current element.

    A number is finished once the next element starts. A string is finished
    by its closing quote, since nothing can follow that.
    """
    index = state[0]
    kept: list[int] = []
    for token_id in allowed:
        new_state = walk_through(seq, state, token_texts[token_id] or "")
        if new_state is None:
            continue
        moved_on = new_state[0] > index
        sealed = new_state[0] == index and seq[index].is_sealed(new_state[1])
        if moved_on or sealed or reached_the_end(seq, new_state):
            kept.append(token_id)
    return kept


def choose_token(
    model: LanguageModel,
    input_ids: list[int],
    seq: Sequence[Element],
    state: SeqState,
    token_texts: Sequence[Optional[str]],
    cache: MaskCache,
    hurry: bool,
) -> int:
    """Ask the model for its favourite token among those the grammar allows.

    The allowed tokens of a state are worked out once and remembered in
    ``cache``. When ``hurry`` is set, only tokens that end the current
    element are considered (if there are none, everything allowed is).
    """
    if state not in cache:
        cache[state] = guest_list(seq, state, token_texts)
    allowed = cache[state]
    if not allowed:
        raise GenerationError("no valid token to continue with")
    if hurry:
        allowed = closers(seq, state, allowed, token_texts) or allowed
    logits = model.get_logits_from_input_ids(input_ids)
    return pick_winner(logits, allowed)


def generate_constrained(
    model: LanguageModel,
    input_ids: list[int],
    seq: Sequence[Element],
    token_texts: Sequence[Optional[str]],
    cache: MaskCache,
) -> str:
    """Write the one text the grammar accepts, with the model steering.

    ``input_ids`` is the model's reading so far and grows as we write.
    Each loop either adds text that could only go one way (no model call
    needed) or lets the model pick a token. An element that rambles past
    its ``budget`` is hurried to its end, and after ``MAX_TOKENS`` model
    steps we give up.

    The trailing space of such certain text is left for the model to
    write: encoded on its own it would not be the token the tokenizer
    normally produces before a quote.
    """
    state = fresh_start(seq)
    pieces: list[str] = []
    steps = 0
    spent = 0
    current = 0
    while not reached_the_end(seq, state):
        if state[0] != current:
            current, spent = state[0], 0
        text = inevitable_text(seq, state).rstrip(" ")
        if text:
            input_ids.extend(text_to_ids(model, text))
        else:
            steps += 1
            if steps > MAX_TOKENS:
                raise GenerationError("generation did not terminate")
            spent += 1
            token = choose_token(
                model, input_ids, seq, state, token_texts, cache,
                hurry=spent > seq[current].budget,
            )
            input_ids.append(token)
            text = token_texts[token] or ""
        pieces.append(text)
        new_state = walk_through(seq, state, text)
        if new_state is None:
            raise GenerationError("generated text left the grammar")
        state = new_state
    return "".join(pieces)
