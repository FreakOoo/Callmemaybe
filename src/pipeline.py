"""From a natural-language prompt to a structured function call."""

import json
import math
from typing import Any, Optional

from .files import CallResult
from .generate import (
    GenerationError,
    LanguageModel,
    MaskCache,
    text_to_ids,
    generate_constrained,
)
from .prompt import ARGUMENTS_PREFIX, build_prompt
from .schema import FunctionDef, name_grammar, parameters_grammar

Caches = dict[tuple[str, str], MaskCache]


def vet_arguments(fn: FunctionDef, raw: dict[str, Any]) -> dict[str, Any]:
    """Make sure the arguments fit ``fn``, and turn numbers into floats."""
    if list(raw) != list(fn.parameters):
        raise GenerationError("generated arguments do not match the schema")
    result: dict[str, Any] = {}
    for key, value in raw.items():
        if fn.parameters[key].type == "number":
            value = float(value)
        if isinstance(value, float) and not math.isfinite(value):
            raise GenerationError(f"argument '{key}' is not a finite number")
        result[key] = value
    return result


def call_function(
    model: LanguageModel,
    prompt: str,
    functions: list[FunctionDef],
    token_texts: list[Optional[str]],
    caches: Caches,
) -> CallResult:
    """Turn one prompt into a call: pick a function, then fill it in."""
    ids = text_to_ids(model, build_prompt(prompt, functions))
    name_text = generate_constrained(
        model,
        ids,
        name_grammar(functions),
        token_texts,
        caches.setdefault(("name", ""), {}),
    )
    name: str = json.loads(name_text)
    fn = next(f for f in functions if f.name == name)
    ids += text_to_ids(model, ARGUMENTS_PREFIX)
    args_text = generate_constrained(
        model,
        ids,
        parameters_grammar(fn),
        token_texts,
        caches.setdefault(("fn", fn.name), {}),
    )
    return CallResult(
        prompt=prompt,
        name=fn.name,
        parameters=vet_arguments(fn, json.loads(args_text)),
    )
