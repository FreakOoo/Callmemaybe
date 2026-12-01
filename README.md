*This project has been created as part of the 42 curriculum by <login>.*

# call me maybe

## Description

Large language models answer questions in prose, but programs need
structured data. This project turns a natural-language request into a
function call: given `"What is the sum of 40 and 2?"` it does **not**
answer `42`, it returns

```json
{"prompt": "What is the sum of 40 and 2?",
 "name": "fn_add_numbers",
 "parameters": {"a": 40.0, "b": 2.0}}
```

The model is the small `Qwen/Qwen3-0.6B`, which is unreliable at writing
JSON when simply asked to. The project makes it reliable with
**constrained decoding**: at every generation step, the tokens that would
break the JSON structure or the function schema are removed before the
next token is chosen. The output is therefore always valid and always
matches `functions_definition.json`, whatever the model "wants" to say.

## Instructions

Requirements: Python 3.10+ and [uv](https://docs.astral.sh/uv/).

```sh
make install     # uv sync (installs numpy, pydantic and llm_sdk)
make run         # runs on data/input/, writes data/output/
make debug       # same, under pdb
make lint        # flake8 + mypy
make lint-strict # flake8 + mypy --strict
make test        # unit tests
make clean       # remove caches and output
```

Custom paths:

```sh
uv run python -m src \
    --functions_definition data/input/functions_definition.json \
    --input data/input/function_calling_tests.json \
    --output data/output/function_calling_results.json
```

The first run downloads the model from the Hugging Face hub. Exit codes:
`0` all prompts processed, `1` fatal error (bad or missing file, model
could not load), `2` some prompts were skipped (reported on stderr).

## Algorithm

Generation is a loop; one iteration produces one token.

1. The prompt is turned into token ids and the model returns **logits**,
   one score per vocabulary token (`get_logits_from_input_ids`).
2. The expected output is described by a *grammar*: a sequence of
   elements, each one a fixed text, a choice between texts, a JSON
   number, an integer or a JSON string. For `fn_add_numbers` the
   parameters grammar is
   `{"a": ` `number` `, "b": ` `number` `}`.
3. A character-level state machine (`src/grammar.py`) tells, for every
   character, whether it keeps the text valid. A token is *allowed* if
   all the characters of its text are accepted one after the other from
   the current state. The text of each token comes from the vocabulary
   file, decoded from the byte-level BPE alphabet (`src/vocab.py`).
4. The logits of every non-allowed token are set to `-inf` and the best
   remaining token is taken (greedy). Only valid text can be produced.
5. Repeat until the grammar is complete.

Each prompt is processed in two constrained passes:

- **Function name**: the grammar accepts only the quoted names found in
  the definition file, so the model *chooses* among the real functions.
- **Arguments**: the grammar is built from the chosen function's
  parameter types (`number`, `integer`, `string`, `boolean`), so every
  argument has the right type and none is missing.

The number automaton follows the JSON grammar (no leading zeros, `1.` is
rejected, optional fraction and exponent). The string automaton handles
quotes, escapes and `\uXXXX`. A number has no end marker: when the next
character does not fit, and the number may legally stop, the state
machine moves on to the next element (that is how `,` ends a number).

## Design decisions

- **Immutable tuple states.** Testing a token never needs a copy or an
  undo: feed its characters, keep the final state or drop it.
- **Forced text is not generated.** When the grammar allows only one
  continuation (`{"a": `, the shared prefix of the function names, the
  rest of a name once it is unambiguous) the text is appended directly
  with `encode`, without calling the model. This saves most forward
  passes, which are the expensive part.
- **Mask cache.** The allowed tokens of a grammar state are computed once
  (scanning ~150k tokens) and reused across prompts.
- **Schema-driven.** Nothing depends on the example files: functions and
  parameter types come from the definition file only.
- **Pydantic** validates the function definitions, the prompts file and
  the results. Errors in the input files become readable messages.
- Number arguments of type `number` are written as floats (`2.0`), as in
  the subject's example.

Limitations: the output uses a fixed layout (no free whitespace), tokens
that are half of a multi-byte character are never allowed (accented text
can only come from whole-character tokens), and arrays/objects as
parameters are not supported (a clear error is raised).

## Performance analysis

Measured on a laptop CPU (no GPU) with the 11 example prompts:

| Metric | Result |
|---|---|
| Valid JSON, schema-compliant | 11/11 (guaranteed by construction) |
| Correct function | 11/11 |
| Correct arguments | 10/11 |
| Total time | about 3 min 10 s |

The one wrong answer is a model-quality error, not a format error: for
"Replace all vowels ..." the model wrote the regex `a|e|i`, forgetting `o`
and `u`. Constrained decoding guarantees the *shape* of the output, not
that the model reasons well.

Speed: almost all the time is spent in the model's forward passes (the
SDK has no KV cache, so the prompt is re-read at each step). Forced text
and the per-state mask cache remove many of them.

![Flame graph of a full run](docs/flamegraph.svg)

The flame graph above was recorded with `py-spy` on the full example run
(`make flamegraph` regenerates it; open the SVG file directly in a
browser to zoom and search). Share of the samples:

| Part | Share |
|---|---|
| Model forward pass (`get_logits_from_input_ids`) | 92.4% |
| Loading the model | 2.3% |
| Grammar: computing allowed tokens | 2.2% |
| Picking the token (`pick_token`) | 0.5% |

So the constrained-decoding logic itself costs only a few percent; the
only way to get substantially faster is to run fewer forward passes,
which is what forced text and the shorter prompt do.

Reliability: each element has a token budget (16 for numbers, 128 for
strings) after which only tokens that close it are allowed, and a
generation is aborted after 256 model steps, so a rambling model can
neither loop forever nor crash the program.

## Challenges

- **Token boundaries.** Tokens do not align with JSON elements (`", "`,
  `12`, `Ġworld`). Checking tokens character by character from the
  current state removes the problem.
- **Byte-level vocabulary.** Vocabulary entries are written in the GPT-2
  byte-to-unicode alphabet (`Ġ` for a space). They are decoded back to
  real text before being checked.
- **Where a number ends.** Handled by letting a finished element hand the
  character over to the next one.
- **Speed.** The SDK has no KV cache, so each step re-reads the whole
  prompt. Forced text, the mask cache and a short prompt keep the
  runtime reasonable.
- **Quality, not validity.** Constrained decoding guarantees valid
  output, not correct reasoning: the model can still pick weak arguments
  (for example an incomplete regular expression). The prompt asks it to
  copy values exactly and to make patterns cover every case.

## Testing strategy

`make test` runs unit tests (`tests/`):

- number, integer, boolean and string grammars, on valid and invalid
  inputs (leading zeros, `1.`, bad escapes, unterminated strings);
- the token mask at several states, using a small fake vocabulary;
- the generation loop with a fake model that "wants" invalid output: the
  result must still follow the grammar, and endless strings must stop
  with a clear error;
- forced text, argument checks, and reading/writing files (missing file,
  invalid JSON, wrong shape).

End to end, the program was run on the real model with the example files
and the output was checked against the definitions. Other edge cases to
try: empty strings, large numbers, special characters, functions with
several parameters, ambiguous prompts.

## Example usage

```sh
$ make run
11/11 prompts written to data/output/function_calling_results.json
```

```json
[
  {
    "prompt": "Greet shrek",
    "name": "fn_greet",
    "parameters": {"name": "shrek"}
  }
]
```

## Resources

- 3Blue1Brown, *Large Language Models, explained briefly* and the
  *Transformers* chapter of the deep learning series.
- Andrej Karpathy, *Let's build the GPT Tokenizer*.
- Willard & Louf, *Efficient Guided Generation for LLMs* (outlines), and
  Beurer-Kellner et al., *Guiding LLMs the Right Way* (arXiv 2403.06988).
- The JSON specification (json.org) for the number and string grammars.

**Use of AI.** An AI assistant (Claude Code) was used to write the
grammar, generation loop, tests and this README, and to run the
end-to-end measurements. Everything was reviewed and tested; the author
can explain each part.
