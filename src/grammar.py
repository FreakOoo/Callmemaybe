"""Character-level grammar used to constrain LLM decoding.

A grammar is a *sequence* of elements. Each element recognises one piece
of JSON text (a fixed literal, one of several strings, a number, ...).
States are plain immutable tuples, so testing a candidate token never
requires copying or undoing anything.

An element is a tuple whose first item names its kind:
``("choice", ("opt1", "opt2", ...))`` is one of several exact strings,
``("number",)`` and ``("integer",)`` are JSON numbers, and
``("string",)`` is a JSON string, quotes included.
"""

from typing import Optional, Sequence, Union

Element = tuple[Union[str, tuple[str, ...]], ...]
ElemState = Union[str, int]
SeqState = tuple[int, ElemState]

DIGITS = "0123456789"
ESCAPES = '"\\/bfnrt'
HEX = "0123456789abcdefABCDEF"

N_START, N_SIGN, N_ZERO, N_INT, N_DOT, N_FRAC, N_E, N_ESIGN, N_EXP = range(9)
N_DONE_PHASES = {N_ZERO, N_INT, N_FRAC, N_EXP}
INT_DONE_PHASES = {N_ZERO, N_INT}

S_OPEN, S_BODY, S_ESC, S_END, S_UNI = 0, 1, 2, 3, 4


def literal(text: str) -> Element:
    """Return an element matching exactly ``text``."""
    return ("choice", (text,))


def choice(options: Sequence[str]) -> Element:
    """Return an element matching exactly one of ``options``."""
    return ("choice", tuple(options))


def fresh_element(elem: Element) -> ElemState:
    """Return the state of ``elem`` before it consumed anything."""
    kind = elem[0]
    if kind == "choice":
        return ""
    if kind == "string":
        return S_OPEN
    return N_START


def _number_step(phase: int, ch: str, integer: bool) -> Optional[int]:
    """Advance the number automaton by one character."""
    if phase == N_START:
        if ch == "-":
            return N_SIGN
        if ch == "0":
            return N_ZERO
        return N_INT if ch in DIGITS else None
    if phase == N_SIGN:
        if ch == "0":
            return N_ZERO
        return N_INT if ch in DIGITS else None
    if phase == N_INT:
        if ch in DIGITS:
            return N_INT
    if phase in (N_ZERO, N_INT) and not integer:
        if ch == ".":
            return N_DOT
        if ch in "eE":
            return N_E
    if phase == N_DOT and ch in DIGITS:
        return N_FRAC
    if phase == N_FRAC:
        if ch in DIGITS:
            return N_FRAC
        if ch in "eE":
            return N_E
    if phase == N_E:
        if ch in "+-":
            return N_ESIGN
        return N_EXP if ch in DIGITS else None
    if phase == N_ESIGN and ch in DIGITS:
        return N_EXP
    if phase == N_EXP and ch in DIGITS:
        return N_EXP
    return None


def _string_step(phase: int, ch: str) -> Optional[int]:
    """Advance the JSON string automaton by one character.

    Phases from ``S_UNI`` up mean "inside a \\uXXXX escape", and
    ``phase - S_UNI`` is the number of hex digits still expected.
    """
    if phase == S_OPEN:
        return S_BODY if ch == '"' else None
    if phase == S_BODY:
        if ch == '"':
            return S_END
        if ch == "\\":
            return S_ESC
        return S_BODY if ord(ch) >= 0x20 else None
    if phase == S_ESC:
        if ch in ESCAPES:
            return S_BODY
        return S_UNI + 4 if ch == "u" else None
    if phase >= S_UNI and ch in HEX:
        left = phase - S_UNI - 1
        return S_BODY if left == 0 else S_UNI + left
    return None


def step_inside(
    elem: Element, state: ElemState, ch: str
) -> Optional[ElemState]:
    """Feed one character to ``elem``; return the new state or None."""
    kind = elem[0]
    if kind == "choice":
        options = elem[1]
        assert isinstance(state, str) and isinstance(options, tuple)
        new = state + ch
        if any(opt.startswith(new) for opt in options):
            return new
        return None
    assert isinstance(state, int)
    if kind == "string":
        return _string_step(state, ch)
    return _number_step(state, ch, kind == "integer")


def may_stop_here(elem: Element, state: ElemState) -> bool:
    """Tell whether ``elem`` may stop in ``state``."""
    kind = elem[0]
    if kind == "choice":
        options = elem[1]
        assert isinstance(options, tuple)
        return state in options
    if kind == "string":
        return state == S_END
    if kind == "integer":
        return state in INT_DONE_PHASES
    return state in N_DONE_PHASES


def fresh_start(seq: Sequence[Element]) -> SeqState:
    """Return the starting state of a sequence of elements."""
    return (0, fresh_element(seq[0]))


def take_a_step(
    seq: Sequence[Element], state: SeqState, ch: str
) -> Optional[SeqState]:
    """Feed one character to the sequence; return the new state or None.

    When the current element refuses ``ch`` but is allowed to stop, we
    move on to the next element and try again (this is how a number
    ends: the ``,`` that follows it is not part of the number).
    """
    idx, elem_state = state
    while idx < len(seq):
        new = step_inside(seq[idx], elem_state, ch)
        if new is not None:
            return (idx, new)
        if not may_stop_here(seq[idx], elem_state):
            return None
        idx += 1
        if idx < len(seq):
            elem_state = fresh_element(seq[idx])
    return None


def reached_the_end(seq: Sequence[Element], state: SeqState) -> bool:
    """Tell whether the whole sequence has been matched."""
    idx, elem_state = state
    return idx == len(seq) - 1 and may_stop_here(seq[idx], elem_state)


def inevitable_text(seq: Sequence[Element], state: SeqState) -> str:
    """Return the text that is certain to come next (maybe empty).

    While a ``choice`` element has a single option left, every remaining
    character of it is forced, and so is any following literal. The
    generation loop can then append that text without asking the model.
    Text shared by several options is *not* forced: the model must see
    the tokens the tokenizer would normally produce when it chooses.
    """
    idx, elem_state = state
    forced = ""
    while idx < len(seq):
        elem = seq[idx]
        if elem[0] != "choice":
            break
        options = elem[1]
        assert isinstance(options, tuple)
        assert isinstance(elem_state, str)
        left = [opt for opt in options if opt.startswith(elem_state)]
        if len(left) != 1:
            break
        forced += left[0][len(elem_state):]
        idx += 1
        if idx < len(seq):
            elem_state = fresh_element(seq[idx])
    return forced


def walk_through(
    seq: Sequence[Element], state: SeqState, text: str
) -> Optional[SeqState]:
    """Feed a whole string; return the final state or None if rejected."""
    current: Optional[SeqState] = state
    for ch in text:
        if current is None:
            return None
        current = take_a_step(seq, current, ch)
    return current


def guest_list(
    seq: Sequence[Element],
    state: SeqState,
    token_texts: Sequence[Optional[str]],
) -> list[int]:
    """Return the ids of every token that keeps the output valid.

    ``token_texts[i]`` is the decoded text of token ``i`` (None for
    tokens that can not be used, such as special tokens).
    """
    allowed: list[int] = []
    for token_id, text in enumerate(token_texts):
        if not text:
            continue
        if walk_through(seq, state, text) is not None:
            allowed.append(token_id)
    return allowed
