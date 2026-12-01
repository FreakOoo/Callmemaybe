"""The rules for what text may come next in the JSON we are writing.

A grammar is a list of elements. Each element knows how to read one piece
of the output: a fixed text, one of several texts, a number or a string.

We walk through the grammar one character at a time and remember where we
are in a small tuple: (which element we are in, where we are inside it).
Since that tuple never changes, trying out a token costs nothing and there
is never anything to undo.
"""

from typing import Any, ClassVar, Optional, Sequence

from pydantic import BaseModel, ConfigDict

DIGITS = "0123456789"
ESCAPES = '"\\/bfnrt'
HEX = "0123456789abcdefABCDEF"

N_START = 0
N_SIGN = 1
N_ZERO = 2
N_INT = 3
N_DOT = 4
N_FRAC = 5
N_E = 6
N_ESIGN = 7
N_EXP = 8
N_CAN_STOP = {N_ZERO, N_INT, N_FRAC, N_EXP}
INT_CAN_STOP = {N_ZERO, N_INT}

S_OPEN = 0
S_BODY = 1
S_ESC = 2
S_END = 3
S_UNI = 4

SeqState = tuple[int, Any]


class Element(BaseModel):
    """One piece of the output, and how to read it character by character.

    The position inside an element is whatever is handy for that element:
    the text read so far for a ``Choice``, a phase number for the others.
    ``budget`` is how many model tokens it may take before we start
    hurrying it to its end.
    """

    model_config = ConfigDict(frozen=True)
    budget: ClassVar[int] = 256

    def fresh(self) -> Any:
        """Position of an element that has not read anything yet."""
        raise NotImplementedError

    def step_inside(self, state: Any, ch: str) -> Any:
        """Read one character; give the new position, or None if refused."""
        raise NotImplementedError

    def may_stop_here(self, state: Any) -> bool:
        """Can the element end at this position?"""
        raise NotImplementedError

    def is_sealed(self, state: Any) -> bool:
        """Has the element ended in a way that nothing more can follow?"""
        return False


class Choice(Element):
    """Exactly one of several texts (a fixed text is a choice of one)."""

    options: tuple[str, ...]

    def fresh(self) -> str:
        """Nothing typed yet."""
        return ""

    def step_inside(self, state: Any, ch: str) -> Optional[str]:
        """Accept the character if some option still starts that way."""
        typed: str = state + ch
        if any(option.startswith(typed) for option in self.options):
            return typed
        return None

    def may_stop_here(self, state: Any) -> bool:
        """We can stop once a whole option has been typed."""
        return state in self.options


class Number(Element):
    """A JSON number, or only a whole number when ``integer`` is set."""

    budget: ClassVar[int] = 16
    integer: bool = False

    def fresh(self) -> int:
        """Nothing read yet."""
        return N_START

    def step_inside(self, state: Any, ch: str) -> Optional[int]:
        """Follow the JSON number rules: no leading zeros, no bare '1.'."""
        if state == N_START:
            if ch == "-":
                return N_SIGN
            if ch == "0":
                return N_ZERO
            return N_INT if ch in DIGITS else None
        if state == N_SIGN:
            if ch == "0":
                return N_ZERO
            return N_INT if ch in DIGITS else None
        if state == N_INT and ch in DIGITS:
            return N_INT
        if state in (N_ZERO, N_INT) and not self.integer:
            if ch == ".":
                return N_DOT
            if ch in "eE":
                return N_E
        if state == N_DOT and ch in DIGITS:
            return N_FRAC
        if state == N_FRAC:
            if ch in DIGITS:
                return N_FRAC
            if ch in "eE":
                return N_E
        if state == N_E:
            if ch in "+-":
                return N_ESIGN
            return N_EXP if ch in DIGITS else None
        if state == N_ESIGN and ch in DIGITS:
            return N_EXP
        if state == N_EXP and ch in DIGITS:
            return N_EXP
        return None

    def may_stop_here(self, state: Any) -> bool:
        """A number can end after a digit, but not after '-' or '1.'."""
        return state in (INT_CAN_STOP if self.integer else N_CAN_STOP)


class String(Element):
    """A JSON string, quotes included."""

    budget: ClassVar[int] = 128

    def fresh(self) -> int:
        """Waiting for the opening quote."""
        return S_OPEN

    def step_inside(self, state: Any, ch: str) -> Optional[int]:
        """Follow the JSON string rules, escapes and \\uXXXX included.

        Positions from ``S_UNI`` up mean we are inside a \\uXXXX escape,
        and ``state - S_UNI`` is how many hex digits are still expected.
        """
        if state == S_OPEN:
            return S_BODY if ch == '"' else None
        if state == S_BODY:
            if ch == '"':
                return S_END
            if ch == "\\":
                return S_ESC
            return S_BODY if ord(ch) >= 0x20 else None
        if state == S_ESC:
            if ch in ESCAPES:
                return S_BODY
            return S_UNI + 4 if ch == "u" else None
        if state >= S_UNI and ch in HEX:
            left = state - S_UNI - 1
            return S_BODY if left == 0 else S_UNI + left
        return None

    def may_stop_here(self, state: Any) -> bool:
        """A string is done once its closing quote has been read."""
        return bool(state == S_END)

    def is_sealed(self, state: Any) -> bool:
        """After the closing quote nothing more can be added."""
        return bool(state == S_END)


def literal(text: str) -> Element:
    """An element that only accepts exactly this text."""
    return Choice(options=(text,))


def choice(options: Sequence[str]) -> Element:
    """An element that accepts any one of these texts."""
    return Choice(options=tuple(options))


def fresh_start(seq: Sequence[Element]) -> SeqState:
    """Where we are before reading anything: start of the first element."""
    return (0, seq[0].fresh())


def take_a_step(
    seq: Sequence[Element], state: SeqState, ch: str
) -> Optional[SeqState]:
    """Read one character; give the new state, or None if it is refused.

    If the current element refuses the character but is allowed to stop,
    the next element gets a chance. That is how a number ends: the comma
    after it is not part of the number, it belongs to what comes next.
    """
    idx, inside = state
    while idx < len(seq):
        moved = seq[idx].step_inside(inside, ch)
        if moved is not None:
            return (idx, moved)
        if not seq[idx].may_stop_here(inside):
            return None
        idx += 1
        if idx < len(seq):
            inside = seq[idx].fresh()
    return None


def reached_the_end(seq: Sequence[Element], state: SeqState) -> bool:
    """Is the whole grammar matched? (Last element, and it may stop.)"""
    idx, inside = state
    return idx == len(seq) - 1 and seq[idx].may_stop_here(inside)


def inevitable_text(seq: Sequence[Element], state: SeqState) -> str:
    """Text that has to come next because there is no other way to go.

    While a ``Choice`` has only one option left, the rest of that option
    is certain, and so is any fixed text after it. The generation loop
    adds it without bothering the model. Text shared by several options is
    not included: when the model chooses, it should see the same tokens the
    tokenizer would normally give it.
    """
    idx, inside = state
    certain = ""
    while idx < len(seq):
        element = seq[idx]
        if not isinstance(element, Choice):
            break
        left = [o for o in element.options if o.startswith(inside)]
        if len(left) != 1:
            break
        certain += left[0][len(inside):]
        idx += 1
        if idx < len(seq):
            inside = seq[idx].fresh()
    return certain


def walk_through(
    seq: Sequence[Element], state: SeqState, text: str
) -> Optional[SeqState]:
    """Read a whole text; give the final state, or None if any of it fails."""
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
    """The ids of every token the grammar would let in from here.

    ``token_texts[i]`` is the text of token ``i``, or None when it can't
    be used (special tokens, half of a multi-byte character).
    """
    allowed: list[int] = []
    for token_id, text in enumerate(token_texts):
        if not text:
            continue
        if walk_through(seq, state, text) is not None:
            allowed.append(token_id)
    return allowed
