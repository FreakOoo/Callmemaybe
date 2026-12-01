"""Function definitions and the grammars derived from them."""

import json
from typing import Any

from pydantic import BaseModel

from .grammar import Element, Number, String, choice, literal

VALUE_ELEMENTS: dict[str, Element] = {
    "number": Number(),
    "integer": Number(integer=True),
    "string": String(),
    "boolean": choice(["true", "false"]),
    "null": literal("null"),
}


class ParameterDef(BaseModel):
    """What type one parameter has."""

    type: str


class FunctionDef(BaseModel):
    """A function from the definitions file: name, parameters, return type."""

    name: str
    description: str
    parameters: dict[str, ParameterDef]
    returns: ParameterDef


def load_functions(path: str) -> list[FunctionDef]:
    """Load the functions definitions file and check its shape."""
    with open(path, encoding="utf-8") as handle:
        raw: Any = json.load(handle)
    if not isinstance(raw, list):
        raise ValueError("functions definition must be a JSON array")
    return [FunctionDef.model_validate(item) for item in raw]


def name_grammar(functions: list[FunctionDef]) -> list[Element]:
    """Grammar for writing one of the known function names, in quotes."""
    names = [json.dumps(fn.name) for fn in functions]
    return [literal('"'), choice([n[1:-1] for n in names]), literal('"')]


def parameters_grammar(fn: FunctionDef) -> list[Element]:
    """Grammar for the arguments object of ``fn``, like {"a": 1, "b": 2}."""
    if not fn.parameters:
        return [literal("{}")]
    seq: list[Element] = []
    for index, (pname, param) in enumerate(fn.parameters.items()):
        if param.type not in VALUE_ELEMENTS:
            raise ValueError(f"unsupported type '{param.type}' for {pname}")
        opener = "{" if index == 0 else ", "
        seq.append(literal(f"{opener}{json.dumps(pname)}: "))
        seq.append(VALUE_ELEMENTS[param.type])
    seq.append(literal("}"))
    return seq
