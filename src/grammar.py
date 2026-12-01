"""
Welcome to grammar,
here we decide what the AI can and can't do.
If it breaks the law of grammar it gets beat up.
"""

from typing import Any, ClassVar, Optional, Sequence

from pydantic import BaseModel, ConfigDict

DIGITS = "0123456789"
ESCAPES = '"\\/bfnrt'
HEX = "0123456789abcdefABCDEF"


N_DOT = 4
N_FRAC = 5
N_E = 6
N_ESIGN = 7
N_EXP = 8
N_START = 0
N_SIGN = 1
N_ZERO = 2
N_INT = 3
N_CAN_STOP = {N_ZERO, N_INT, N_FRAC, N_EXP}
INT_CAN_STOP = {N_ZERO, N_INT}
S_BODY = 1
S_ESC = 2
S_END = 3
S_UNI = 4
S_OPEN = 0


SeqState = tuple[int, Any]


class Element(BaseModel):
    """
    I had AI explain this description because I didn't want to explain it.

    One piece of the output, and how to read it character by character.

    The position inside an element is whatever is handy for that element:
    the text read so far for a ``Choice``, a phase number for the others.
    ``budget`` is how many model tokens it may take before we start
    hurrying it to its end.
    """

    model_config = ConfigDict(frozen=True)
    budget: ClassVar[int] = 256

    def fresh(self) -> Any:
        """Position of an element that has not gotten to read anything yet."""
        raise NotImplementedError

    def step_inside(self, state: Any, ch: str) -> Any:
        """Read one character; give the new position, or None if it doesn't
        get accepted."""
        raise NotImplementedError

    def may_stop_here(self, state: Any) -> bool:
        """Is it fine for this element to end at this position?"""
        raise NotImplementedError

    def is_sealed(self, state: Any) -> bool:
        """Has it ended so firmly that nothing else may be added to it?"""
        return False


class Choice(Element):
    """One of several fixed texts. A single fixed text is a choice of one."""

    options: tuple[str, ...]

    def fresh(self) -> str:
        """Currently the thing is empty"""
        return ""

    def step_inside(self, state: Any, ch: str) -> Optional[str]:
        """Accept the character if some option still starts that way."""
        typed: str = state + ch
        if any(option.startswith(typed) for option in self.options):
            return typed
        return None

    def may_stop_here(self, state: Any) -> bool:
        """We can stop once one whole option has been typed out."""
        return state in self.options


class Number(Element):
    """A JSON number, or only a whole number but only when ``integer`` is
    set.(allegedly)"""

    budget: ClassVar[int] = 16
    integer: bool = False

    def fresh(self) -> int:
        """IT IS EMPTY"""
        return N_START

    def step_inside(self, state: Any, ch: str) -> Optional[int]:
        """
        Apparently there are JSON number rules
        and they say: no leading zeros, no lonely 1. etc.
        so I made my code not do that.
        not fun"""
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
        """A number can end after a digit, but not after '-' or '1.' because
        that would be invalid and or ugly."""
        return state in (INT_CAN_STOP if self.integer else N_CAN_STOP)


class String(Element):
    """A JSON string, wit da quotes included."""

    budget: ClassVar[int] = 128

    def fresh(self) -> int:
        """Waiting for the opening quote."""
        return S_OPEN

    def step_inside(self, state: Any, ch: str) -> Optional[int]:
        """
        Follow the JSON string rules.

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
        """After the closing quote that's the end, stop adding."""
        return bool(state == S_END)


def literal(text: str) -> Element:
    """An element that only accepts this text."""
    return Choice(options=(text,))


def choice(options: Sequence[str]) -> Element:
    """An element that accepts one of the following."""
    return Choice(options=tuple(options))


def fresh_start(seq: Sequence[Element]) -> SeqState:
    """We are at the start."""
    return (0, seq[0].fresh())


def take_a_step(
    seq: Sequence[Element], state: SeqState, ch: str
) -> Optional[SeqState]:
    """Read one character; give your state, or None if refused.

    If the current element refuses the character but is allowed to stop,
    the next element gets a chance. that's how nums end, the comma
    after it is not part of it. It belongs to what comes next.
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
    """
    Text that comes next becaus e there is no other choice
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
    """Read a whole text; give the final state, or None if any if it messes
    up."""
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
    """
    The ids of every token the grammar SHOULD let in from here

    """
    allowed: list[int] = []
    for token_id, text in enumerate(token_texts):
        if not text:
            continue
        if walk_through(seq, state, text) is not None:
            allowed.append(token_id)
    return allowed
