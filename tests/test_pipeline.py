"""Tests for forced text, generation and file handling."""

import json
import os
import tempfile
import unittest
from typing import Any, Optional

from src.files import CallResult, load_prompts, write_results
from src.generate import GenerationError, generate_constrained
from src.grammar import feed_text, forced_text, seq_init
from src.pipeline import Caches, call_function, coerce
from src.schema import FunctionDef, name_grammar, parameters_grammar

FUNCS = [
    FunctionDef.model_validate(raw) for raw in [
        {"name": "fn_add", "description": "add",
         "returns": {"type": "number"},
         "parameters": {"a": {"type": "number"}, "b": {"type": "number"}}},
        {"name": "fn_greet", "description": "hi",
         "returns": {"type": "string"},
         "parameters": {"name": {"type": "string"}}},
    ]
]


class FakeTensor:
    """Mimics the part of a torch tensor the code uses."""

    def __init__(self, ids: list[int]) -> None:
        """Store the fake model data."""
        self.ids = ids

    def tolist(self) -> list[list[int]]:
        """Return the ids as a 2-D list."""
        return [self.ids]


class FakeModel:
    """Character-level model that always prefers the next wanted token."""

    def __init__(self, texts: list[Optional[str]], wanted: list[int]) -> None:
        """Store the fake model data."""
        self.texts = texts
        self.wanted = wanted
        self.calls = 0

    def encode(self, text: str) -> Any:
        """Encode char by char, skipping chars outside the vocab."""
        ids = [self.texts.index(c) for c in text if c in self.texts]
        return FakeTensor(ids)

    def get_logits_from_input_ids(self, input_ids: list[int]) -> list[float]:
        """Give the highest score to the next wanted token."""
        logits = [0.0] * len(self.texts)
        logits[self.wanted[self.calls]] = 10.0
        self.calls += 1
        return logits


CHARS = list('{}": ,.-0123456789abcdefghijklmnopqrstuvwxyz_')


class PipelineTest(unittest.TestCase):
    """Check the generation loop with a fake model."""

    def test_forced_text(self) -> None:
        """Text with a single possible continuation is forced."""
        seq = parameters_grammar(FUNCS[0])
        self.assertEqual(forced_text(seq, seq_init(seq)), '{"a": ')
        state = feed_text(seq, seq_init(seq), '{"a": 1')
        assert state is not None
        self.assertEqual(forced_text(seq, state), "")
        names = name_grammar(FUNCS)
        self.assertEqual(forced_text(names, seq_init(names)), '"')

    def test_generation_follows_model_and_grammar(self) -> None:
        """The model chooses among allowed tokens."""
        texts: list[Optional[str]] = [*CHARS]
        wanted = [texts.index(c) for c in " 12, 7}"]
        model = FakeModel(texts, wanted)
        seq = parameters_grammar(FUNCS[0])
        out = generate_constrained(model, [], seq, texts, {})
        self.assertEqual(out, '{"a": 12, "b": 7}')

    def test_model_cannot_break_grammar(self) -> None:
        """A model wanting invalid text still yields valid JSON."""
        texts: list[Optional[str]] = [*CHARS]
        model = FakeModel(texts, [texts.index("x")] * 300)
        seq = parameters_grammar(FUNCS[0])
        out = generate_constrained(model, [], seq, texts, {})
        self.assertEqual(sorted(json.loads(out)), ["a", "b"])

    def test_endless_string_is_closed(self) -> None:
        """A string that never ends is closed at its budget."""
        texts: list[Optional[str]] = [*CHARS]
        model = FakeModel(texts, [texts.index("a")] * 400)
        seq = parameters_grammar(FUNCS[1])
        out = generate_constrained(model, [], seq, texts, {})
        value = json.loads(out)["name"]
        self.assertTrue(set(value) == {"a"} and 128 <= len(value) <= 130)

    def test_endless_number_is_ended(self) -> None:
        """A number that never ends is ended at its budget."""
        texts: list[Optional[str]] = [*CHARS]
        model = FakeModel(texts, [texts.index("1")] * 400)
        seq = parameters_grammar(FUNCS[0])
        out = generate_constrained(model, [], seq, texts, {})
        values = json.loads(out)
        for key in ("a", "b"):
            self.assertTrue(16 <= len(str(values[key])) <= 18)

    def test_total_budget(self) -> None:
        """The total step cap raises GenerationError."""
        texts: list[Optional[str]] = [*CHARS]
        model = FakeModel(texts, [texts.index("a")] * 400)
        seq = [("string",)] * 4
        with self.assertRaises(GenerationError):
            generate_constrained(model, [], seq, texts, {})

    def test_call_function(self) -> None:
        """A prompt becomes a function name and typed arguments."""
        texts: list[Optional[str]] = [*CHARS]
        wanted = [texts.index(c) for c in "fn_a 3, 5}"]
        model = FakeModel(texts, wanted)
        caches: Caches = {}
        result = call_function(model, "x", FUNCS, texts, caches)
        self.assertEqual(result.name, "fn_add")
        self.assertEqual(result.parameters, {"a": 3.0, "b": 5.0})

    def test_coerce_rejects_wrong_keys(self) -> None:
        """Wrong keys and infinite numbers are rejected."""
        with self.assertRaises(GenerationError):
            coerce(FUNCS[0], {"a": 1})
        with self.assertRaises(GenerationError):
            coerce(FUNCS[0], {"a": 1e999, "b": 1})


class FilesTest(unittest.TestCase):
    """Check input validation and output writing."""

    def write(self, folder: str, name: str, content: str) -> str:
        """Write a file and return its path."""
        path = os.path.join(folder, name)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(content)
        return path

    def test_bad_inputs_raise_value_error(self) -> None:
        """Bad input files raise readable errors."""
        with tempfile.TemporaryDirectory() as tmp:
            for content in ["{", "{}", '[{"x": 1}]', '["a"]']:
                path = self.write(tmp, "in.json", content)
                with self.assertRaises(ValueError):
                    load_prompts(path)
            with self.assertRaises(ValueError):
                load_prompts(os.path.join(tmp, "missing.json"))

    def test_round_trip(self) -> None:
        """Written results can be read back unchanged."""
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "sub", "out.json")
            write_results(out, [CallResult(
                prompt="p", name="fn", parameters={"a": 2.0})])
            with open(out, encoding="utf-8") as handle:
                self.assertEqual(json.load(handle), [
                    {"prompt": "p", "name": "fn", "parameters": {"a": 2.0}}])


if __name__ == "__main__":
    unittest.main()
