*This project has been created as part of the 42 curriculum by mchopin.*

# call me maybe

## Description

Large language models answer questions in natural language aka, normal speech.
But computers are more picky. This project turns natural-language requests
into a function call: given `"What is the sum of 40 and 2?"` it does **not**
answer `42`, it returns a formatted answer like this:

```json
{"prompt": "What is the sum of 40 and 2?",
 "name": "fn_add_numbers",
 "parameters": {"a": 40.0, "b": 2.0}}
```

The model is small and DUMB, it is stubborn and sometimes insane.
It's name is `Qwen/Qwen3-0.6B`. It is unreliable at writing
JSON when simply asked to. This project makes it reliable using
**constrained decoding**. At every step, the tokens that would
break the JSON structure or the function schema is ignored, the model
gets hit on the head, and th enext token is chosen.
Now the output cannot be wrong !

## Instructions

[uv](https://docs.astral.sh/uv/).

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


## Algorithm

Generation is a loop; each iteration produces one token (chunk of info).

1. The prompt gets made into token ids and the model returns **logits**.
   one score (how good of a output it is) per vocabulary token.

2. The expected output is described by a *grammar*, aka rules. In this
    case a sequence of elements. that it has to slot info into.
    For example if I say " 1 +  1", if it gives me anything other than a number,
    hit it on the head, try again, 0/100 on this one.

3.  `src/grammar.py` says for every
   character, if it keeps the text valid or not.

4. The logits of every non-allowed token are set to `-inf`, this is
    how you hit the AI on the head and tell it that sucks. The best
   remaining token is taken. Only valid text can be produced.

5. Repeat until grammar is complete and happy.


## Design decisions
Honestly whatever works, with AI wrangling there's always
quite a lot of ugly trial and effort, I don't like this type of task.


Limitations: the output uses a fixed layout. Pretty self explanatory.

## Performance analysis

Measured on my lenovo ideapad 3.1 (old) (no GPU) with the 11 example prompts:

| Metric | Result |
|---|---|
| Valid JSON, schema-compliant | 11/11 (guaranteed by construction) |
| Correct function | 11/11 |
| Correct arguments | 10/11 |
| Total time | about 3 min 10 s |

The one wrong answer is a model-quality error, not a format error, and not 
particularly avoidable (not fun): for "Replace all vowels ..." the model wrote the regex `a|e|i`, forgetting `o`
and `u`.
Constrained decoding can guarantee the shape of the output, but
a determined AI can write nonsense anyway if it tries hard enough.


![Flame graph of a full run](docs/flamegraph.svg)


| Part | Share |
|---|---|
| Model forward pass (`get_logits_from_input_ids`) | 92.4% |
| Loading the model | 2.3% |
| Grammar: computing allowed tokens | 2.2% |
| Picking the token (`pick_token`) | 0.5% |


## Challenges

Working with dumb small models is always horrible.
I really really don't like this project.


## Resources

- 3Blue1Brown, *Large Language Models, explained briefly* and the
  *Transformers* chapter of the deep learning series.
- Andrej Karpathy, *Let's build the GPT Tokenizer*.
- Willard & Louf, *Efficient Guided Generation for LLMs* (outlines), and
  Beurer-Kellner et al., *Guiding LLMs the Right Way* (arXiv 2403.06988).
- The JSON specification (json.org) for the number and string grammars.
- My old uni curriculum
- My master's curriculum
- Geeksforgeeks

**Use of AI.** I used claude to handle parsing, because every python project
needing 500 lines of parsing code is not very pedagogical anymore, at this point it's
somewhat trivial to do and takes a lot of time.

Also because my code was very messy I ran it through AI
for a final polish to clean everything up and catch inconsistencies.
