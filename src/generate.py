"""The loop where the model writes one token at a time, inside the rules."""

from typing import Any, Optional, Protocol, Sequence

import numpy as np

from .grammar import (
    Element,
    SeqState,
    fresh_start,
    guest_list,
    inevitable_text,
    reached_the_end,
    walk_through,
)

MAX_TOKENS = 256

MaskCache = dict[SeqState, list[int]]


class GenerationError(Exception):
    """The model us an unsalvagable idiot"""


class LanguageModel(Protocol):
    """The two things we need from the model, nothing more."""

    def get_logits_from_input_ids(self, input_ids: list[int]) -> list[float]:
        """Grade tokens based on how reasonabl ethey are."""

    def encode(self, text: str) -> Any:
        """Turn text into token ids as vectors which they may or may not
        like."""


def text_to_ids(model: LanguageModel, text: str) -> list[int]:
    """Turn text into a a list of token ids."""
    ids: list[int] = model.encode(text).tolist()[0]
    return ids


def pick_winner(logits: Sequence[float], allowed: list[int]) -> int:
    """The best token amogus the allowed ones gets crowned.

    Everyone else gets -inf and a bang on the head, so they can never win.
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
    """
    Of the allowed tokens, the ones that finish the current element.

    A number is considered finished only once the next element starts.
    A string is considered finished when we see cloning quotes, because
    nothing should be able to come after that (hopefully).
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
    """
    Ask the stupid model what it's favourite token is.

    The good ones are remembered and put in cache.
    When ``hurry`` is on, only tokens that can end it are taken
    into account.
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
    """
    Write the one only thing thah Mr grammar accepts.
    There is more to it but I don't want to get into it more than that.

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
                model,
                input_ids,
                seq,
                state,
                token_texts,
                cache,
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
