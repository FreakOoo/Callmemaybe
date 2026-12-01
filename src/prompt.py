"""Prompt shown to the model before the constrained generation."""

from .schema import FunctionDef

INSTRUCTIONS = (
    "Pick the function that answers the request and fill in its arguments."
)

ARGUMENTS_PREFIX = "\nArguments: "


def describe(fn: FunctionDef) -> str:
    """One line describing a function and its parameters."""
    params = ", ".join(f"{k} ({v.type})" for k, v in fn.parameters.items())
    return f"- {fn.name}: {fn.description} parameters: {params}"


def build_prompt(request: str, functions: list[FunctionDef]) -> str:
    """Return the text ending right where the function name starts."""
    catalog = "\n".join(describe(fn) for fn in functions)
    return (
        f"{INSTRUCTIONS}\nFunctions:\n{catalog}\n"
        f"Request: {request}\nFunction: "
    )
