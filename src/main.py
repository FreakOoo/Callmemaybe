"""Command-line entry point."""

import argparse
import importlib
import sys
from typing import Optional

from pydantic import ValidationError

from .files import CallResult, load_prompts, write_results
from .generate import GenerationError
from .pipeline import Caches, call_function
from .schema import load_functions
from .vocab import load_token_texts

DEFAULT_FUNCTIONS = "data/input/functions_definition.json"
DEFAULT_INPUT = "data/input/function_calling_tests.json"
DEFAULT_OUTPUT = "data/output/function_calling_results.json"


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Read the command-line options."""
    parser = argparse.ArgumentParser(
        prog="python -m src",
        description="Turn natural-language prompts into function calls.",
    )
    parser.add_argument("--functions_definition", default=DEFAULT_FUNCTIONS)
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> int:
    """Do the whole job. Exit code 0: all good, 1: fatal, 2: some skipped."""
    try:
        functions = load_functions(args.functions_definition)
        prompts = load_prompts(args.input)
    except (ValueError, ValidationError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    if not functions:
        print("Error: no function is defined", file=sys.stderr)
        return 1
    try:
        model = importlib.import_module("llm_sdk").Small_LLM_Model()
        token_texts = load_token_texts(model.get_path_to_vocab_file())
    except Exception as err:
        print(f"Error: can not load the model: {err}", file=sys.stderr)
        return 1
    results: list[CallResult] = []
    caches: Caches = {}
    for item in prompts:
        try:
            results.append(
                call_function(model, item.prompt, functions, token_texts,
                              caches)
            )
        except (GenerationError, ValueError) as err:
            print(f"Skipped '{item.prompt}': {err}", file=sys.stderr)
    try:
        write_results(args.output, results)
    except ValueError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    print(f"{len(results)}/{len(prompts)} prompts written to {args.output}")
    return 0 if len(results) == len(prompts) else 2


def main() -> int:
    """What ``python -m src`` runs. Ctrl-C ends quietly with code 130."""
    try:
        return run(parse_args())
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        return 130
