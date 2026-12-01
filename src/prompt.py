"""Prompt shown to the model before the constrained generation."""

from .schema import FunctionDef

INSTRUCTIONS = (
    "Pick the function that answers the request and fill in its arguments."
)

ARGUMENTS_PREFIX = "\nArguments: "


def blurb(fn: FunctionDef) -> str:
    """One line about a function, for the list the model gets to see."""
    params = ", ".join(f"{k} ({v.type})" for k, v in fn.parameters.items())
    return f"- {fn.name}: {fn.description} parameters: {params}"


def build_prompt(request: str, functions: list[FunctionDef]) -> str:
    """Everything the model reads before it writes the function name."""
    catalog = "\n".join(blurb(fn) for fn in functions)
    return (
        f"{INSTRUCTIONS}\nFunctions:\n{catalog}\n"
        f"Request: {request}\nFunction: "
    )
