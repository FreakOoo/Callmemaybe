"""Tests for the constrained-decoding grammar."""

import json
import unittest
from typing import Optional

from src.grammar import (
    allowed_token_ids, feed_text, seq_complete, seq_init,
)
from src.schema import FunctionDef, name_grammar, parameters_grammar

FUNCS = [
    FunctionDef.model_validate(raw) for raw in [
        {"name": "fn_add", "description": "", "returns": {"type": "number"},
         "parameters": {"a": {"type": "number"}, "b": {"type": "number"}}},
        {"name": "fn_greet", "description": "", "returns": {"type": "string"},
         "parameters": {"name": {"type": "string"}}},
        {"name": "fn_flag", "description": "", "returns": {"type": "string"},
         "parameters": {"n": {"type": "integer"}, "f": {"type": "boolean"}}},
    ]
]


def accepts(fn: FunctionDef, text: str) -> bool:
    """True if ``text`` is a complete, valid parameters object."""
    seq = parameters_grammar(fn)
    state = feed_text(seq, seq_init(seq), text)
    return state is not None and seq_complete(seq, state)


class GrammarTest(unittest.TestCase):
    """Check what the grammars accept and reject."""

    def test_numbers(self) -> None:
        """Numbers follow the JSON grammar."""
        for good in ["1", "-2.5", "0", "10e3", "3.14E-2"]:
            self.assertTrue(accepts(FUNCS[0], '{"a": %s, "b": 1}' % good))
        for bad in ["01", "-", "1.", ".5", "1e", "abc"]:
            self.assertFalse(accepts(FUNCS[0], '{"a": %s, "b": 1}' % bad))

    def test_integer_and_boolean(self) -> None:
        """Integers reject fractions; booleans reject other words."""
        self.assertTrue(accepts(FUNCS[2], '{"n": 42, "f": true}'))
        self.assertFalse(accepts(FUNCS[2], '{"n": 4.2, "f": true}'))
        self.assertFalse(accepts(FUNCS[2], '{"n": 4, "f": yes}'))

    def test_strings(self) -> None:
        """Strings handle escapes and reject unterminated text."""
        for good in ['"shrek"', '""', r'"a\"b"', r'"é"', '"é"']:
            self.assertTrue(accepts(FUNCS[1], '{"name": %s}' % good))
        for bad in ['"a', 'a', r'"\x"', r'"\u12"', '"a"b"']:
            self.assertFalse(accepts(FUNCS[1], '{"name": %s}' % bad))

    def test_output_is_valid_json(self) -> None:
        """Accepted text parses with json.loads."""
        text = '{"a": -2.5e3, "b": 7}'
        self.assertTrue(accepts(FUNCS[0], text))
        self.assertEqual(json.loads(text), {"a": -2500.0, "b": 7})

    def test_name_grammar(self) -> None:
        """Only known function names are accepted."""
        seq = name_grammar(FUNCS)
        state = feed_text(seq, seq_init(seq), '"fn_greet"')
        self.assertIsNotNone(state)
        assert state is not None
        self.assertTrue(seq_complete(seq, state))
        self.assertIsNone(feed_text(seq, seq_init(seq), '"fn_nope'))

    def test_token_mask(self) -> None:
        """The mask keeps only tokens that fit the state."""
        vocab: list[Optional[str]] = [
            "{", '{"a": ', "1", "12", ".", "-", ", ", ",", "x", "", None,
        ]
        seq = parameters_grammar(FUNCS[0])
        start = seq_init(seq)
        self.assertEqual(allowed_token_ids(seq, start, vocab), [0, 1])
        state = feed_text(seq, start, '{"a": ')
        assert state is not None
        self.assertEqual(allowed_token_ids(seq, state, vocab), [2, 3, 5])
        state = feed_text(seq, state, "1")
        assert state is not None
        self.assertEqual(
            allowed_token_ids(seq, state, vocab), [2, 3, 4, 6, 7],
        )


if __name__ == "__main__":
    unittest.main()
