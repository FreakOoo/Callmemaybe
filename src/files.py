"""Reading the prompt file and writing the results."""

import json
import os
from typing import Any

from pydantic import BaseModel


class PromptItem(BaseModel):
    """One entry of the prompts file."""

    prompt: str


class CallResult(BaseModel):
    """One entry of the output file."""

    prompt: str
    name: str
    parameters: dict[str, Any]


def read_jason(path: str) -> Any:
    """Load a JSON file. Whatever goes wrong becomes a readable ValueError."""
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        raise ValueError(f"file not found: {path}") from None
    except json.JSONDecodeError as err:
        raise ValueError(f"invalid JSON in {path}: {err}") from None
    except OSError as err:
        raise ValueError(f"can not read {path}: {err}") from None


def load_prompts(path: str) -> list[PromptItem]:
    """Load the prompts file and check every entry has a prompt."""
    raw = read_jason(path)
    if not isinstance(raw, list):
        raise ValueError(f"{path} must contain a JSON array")
    items: list[PromptItem] = []
    for index, entry in enumerate(raw):
        if not isinstance(entry, dict) or not isinstance(
            entry.get("prompt"), str
        ):
            raise ValueError(f"{path}: entry {index} has no string 'prompt'")
        items.append(PromptItem(prompt=entry["prompt"]))
    return items


def write_results(path: str, results: list[CallResult]) -> None:
    """Save the results as a JSON array, making the folder if it is missing."""
    folder = os.path.dirname(path)
    try:
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump([r.model_dump() for r in results], handle,
                      indent=2, ensure_ascii=False)
            handle.write("\n")
    except OSError as err:
        raise ValueError(f"can not write {path}: {err}") from None
