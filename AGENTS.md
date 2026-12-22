# AGENTS.md

Guidance for coding agents and developers that use this package in another project, or change it here. The README
is the short introduction; this file holds the whole API, the configurations and the measurements.

## What it is

`iris360` turns a prompt, up to four photographs, or both into one 360-degree equirectangular panorama of 3200 x 1600
with the published variants of iris-360, 9B parameters each: `dev` (guidance-distilled, 50 steps, the default),
`fast` (8 steps) and `base` (the guided research model, which takes a guidance scale and a negative prompt).
Everything is in the Hugging Face repository `speridlabs/iris-360`: the text encoder (the whole Qwen3), tokenizer,
autoencoder and scheduler once at its root; one folder per variant (`Iris-360-dev/`, `Iris-360-fast/`,
`Iris-360-dev-base/`) holding only its transformer and its capability record; and the 8-bit copies beside
them (`Iris-360-dev-int8/`, `Iris-360-fast-int8/`, `text_encoder-int8/`). `iris360/weights.py` reads that layout.

The model and this code are licensed for noncommercial use only (`LICENSE.md`), and the model is also subject to the
FLUX Non-Commercial License v2.1 (`LICENSE-FLUX.md`). Do not build commercial or hosted services on them without the
written permission the licence names.

## Using it

- `Iris360Pipeline.from_pretrained("speridlabs/iris-360", variant="dev")`, then
  `pipeline(prompt, images=[...], seed=...)` returns a `Panorama`; `panorama.save("out.png")` writes it with the
  metadata 360-degree viewers read. From a shell: `python -m iris360.sample --help`.
- Use `dev` unless a request needs speed (`fast`) or its own guidance (`base`, with `cfg=` and `negative=`). Never
  make `base` a default.
- **Load once and keep it.** Loading reads about 15 GiB of weights (28 GiB at full precision). A service loads the
  pipeline once when it starts and keeps it in memory for every request, one request at a time per loaded pipeline. The Hugging Face Space
  (`demo/app.py`) does exactly that with `dev` and `fast`: the second is loaded with `share=` the first, so the two
  hold one text encoder and one autoencoder. On a local card the demo loads both only when `fit_together`
  (`model/memory.py`) says they fit; otherwise it holds one at a time with the automatic placement, `fast` first,
  and a request for the other loads it in its place (`demo/pipelines.py`).
- `examples/` holds runnable scripts: `warm_loop.py` (a file of prompts, one load), `photo_batch.py` (a folder of
  photographs), `serve.py` (a minimal single-threaded HTTP worker: `POST /panorama` with JSON, 400 on a refused
  request, `GET /health`) and `low_memory.py` (placements set by hand for small cards).
- Only supported values are accepted: width 3200 for every variant, at most four photographs, 8 steps for `fast`,
  no `cfg` or `negative` for `dev` and `fast`. Each refusal raises `InvalidRequestError` saying what to use; catch it
  (a service returns it as a 400) rather than retrying with other values.
- `device="auto"` (the default) places the model for the card and refuses, before any work, a request the card
  cannot hold; `pipeline.model.memory` is the plan and its log line says why.
- `pipeline.model` is the model class (`DevDistilled`, `DevFast`, `DevBase`) with the memory controls:
  `enable_vae_tiling()`, `park_text_encoder()`, `enable_model_cpu_offload()`, `compile()`. Presets
  (`iris360.load("lowest-memory")`, `"fastest"`, `"quality"`, `"apple-silicon"`) apply them for a kind of hardware.
- Each phase is logged on the `iris360` logger at INFO. A model loaded while stderr is a terminal prints them there
  unless the application configured logging (`iris360.progress.show_on_terminal`); `IRIS360_QUIET=1` or
  `iris360.progress.show(quiet=True)` keeps them to warnings and errors, and `show()` prints them anywhere.
- Tests that need a model without the published weights build a tiny repository: see `tests/tiny.py`.

## Prompt enhancer

The models read best a prompt laid out by direction: what the place is, then what is ahead, to the right, behind, to
the left, overhead and underfoot, with materials, colours and light. A prompt gives a better panorama once it
is written out that way, so the package rewrites it first with the language model already in the model repository:
the text encoder (`text_encoder/`, or `text_encoder-int8/`) is loaded whole once, encodes every prompt with its first
27 layers and writes with all of them. No network, no key, no second copy of the weights.

```python
from iris360 import EnhancerConfig, Iris360Pipeline

pipeline = Iris360Pipeline.from_pretrained(
    "speridlabs/iris-360", variant="fast", enhancer=EnhancerConfig(temperature=0.7)
)  # the default; enhancer=None loads the text encoder alone and never rewrites
panorama = pipeline("a lighthouse on a rocky island in a storm", seed=7)
panorama.prompt.text, panorama.prompt.rewritten, panorama.prompt.reason
pipeline("a long description of your own ...", enhance=False)  # sent as typed
```

When it rewrites (`iris360.text.enhancer`):

- every prompt alone, for every variant: on by default;
- a prompt with photographs: sent as typed unless the call passes `enhance=True`, because the writer cannot see the
  photographs: rewritten, three prompts that came with photographs of a room lost that room to the rewrite's own
  view ahead, where the first photograph goes (`fast`, one seed); sent as typed, the room stayed;
- photographs alone: never, there is nothing to rewrite;
- `enhance=False` (`--no-enhance` on the command line) or `raw_prompt=True`: never;
- `EnhancerConfig(keep_words=n)` sends a prompt of `n` words or more as written (unless the call passes
  `enhance=True`); it is not set by default.

What it asks for (`iris360/text/instructions.py`, about 20 KB): the world the prompt asks for, imagined whole and
written as seven paragraphs (the place, then ahead, to the right, behind the observer, to the left, overhead and
underfoot), 230 to 290 words in English, in plain visual words. Its parts, then one worked example:

1. **The person's words.** Everything named stays, with its number, colour, material, light and standpoint; nothing is
   dropped or contradicted. Their own terms stay as typed (the name of a world, a game, a film, a real place) and
   are explained: what that kind of world looks like, in things that are seen.
2. **The whole world, imagined first.** Before it writes, the writer plans what the idea implies (a named world
   brings its place, hour, weather and mood), where each thing stands, its colours and materials, the light and
   the palette.
3. **An epic world.** The place at its best: a grand main subject, depth and height, a striking light, colours that
   play against each other, a long view, water or glass that reflects.
4. **A clean picture.** Eight to twelve things, each one clear, with open ground around the observer; overhead and
   underfoot kept simple; one frozen instant; one main light.
5. **The rules.** Always English (asked words stay as typed, inside their quotes). Only what is seen: no feelings, no
   story, no camera or quality words. Every closed place shows a door or a doorway, open onto another room, a
   corridor or the way outside; indoors stays indoors. No people unless the prompt asks for them. Asked words are
   written once, large and ahead, as `the text "OPEN 24H"` on the one thing that carries them.
6. **The look.** No style unless the prompt names or implies one; then it is stated once and described by how it is
   made, in things that are seen.

One call to the writer per request, and what it wrote is sent as written: no code reads the prompt before the call or
mends the answer after it, and whatever a rewrite must hold is said in the instructions. The request is the prompt as
typed, then one line that asks for the description in English. An empty answer sends the prompt as typed, and
`panorama.prompt.reason` says so. A rewrite with fewer words than the prompt as typed says "shortened" with both
counts, also in a WARNING line. The rewrite is sampled with the request's seed: the same request and seed give the
same text, and the caller's random state is left as it was.

The language model follows the instructions most of the time, not every time, and nothing corrects it: read
`panorama.prompt.text`, and write the prompt yourself (`enhance=False`) when a detail must hold.

What the single call gives, counted on fixed requests:

| On 60 fixed requests | |
|---|---|
| Rewrites laid out by direction, a paragraph for each view | 60 of 60 |
| Interiors whose rewrite names an open door, a doorway or a corridor | 24 of 31 |
| Interiors whose rewrite shows the open sky | 0 of 31 |
| Requests without asked words whose rewrite writes something | 8 of 48 |
| Asked words written exactly, in quotes | 12 of 12 |
| Asked words written exactly and only once | 7 of 12 |
| Rewrites that name people the prompt did not ask for | 6 of 60 |
| Rewrites with crowding words or counts above three | 11 of 60 |
| Words of a rewrite, on average (shortest to longest) | 278 (218 to 362) |
| Seconds of a rewrite, on average (one call) | 11.3 |

The requests are `tests/data/enhancer-requests.json` (20 interiors, 12 that ask for words, 10 short ideas, 6 long prompts, 6 in Spanish, 6 outdoors), each with its seed, rewritten by the 8-bit text encoder of `dev` and `fast` on one B300 with nothing else on it; the counts are read from the prompt each request sent.

Where it writes, and what it costs:

| | full precision | 8-bit weights (the default) |
|---|---|---|
| The whole language model over the cut encoder | 4.39 GiB more | 2.20 GiB more |
| A rewrite's working set on the card | 1.09 to 1.10 GiB | 1.84 to 1.85 GiB |
| One rewrite of 243 to 334 words, one call, B300 | 7.0 to 10.4 s | 9.8 to 14.1 s |

Measured with 6 prompts per precision on one B300 with nothing else on it; the encoder's cut view encoded bit for bit as the cut encoder on that card. With the text encoder in host memory (the 16 GB placement, forced on the B300), a request's rewrite, with the encoding of its caption on the card, took 35.2 s the first time (its moves included: the transformer's host copy is made and the language model pinned then) and 16.1 s after, at a card peak of 10.5 GiB; with the enhancer off, the caption is encoded in host memory, in 3.6 s.

The language model writes where the text encoder encodes: on the card, or copied there for the rewrite when the
placement parks or offloads it. Where the text encoder lives in host memory beside a transformer on the card (the
placement of a 16 GB card), it is copied to the card for the rewrite while the transformer steps out to host memory;
the transformer's host copy is kept (pinned when the machine allows), so later rewrites only copy it back. The
rewritten caption is encoded there too, before the language model leaves the card. The memory
plan prices that phase (`Planner.need`), and with the enhancer a 24 GB card parks the text encoder for four
photographs.

The `Enhancer` works with any object that has `write(system, request, *, seed) -> str` (a `Writer`), for instance to
test it or to try another language model: `Enhancer(writer, EnhancerConfig())(prompt, seed=0)`.

## Weights, precision and speed

`precision=` (`--precision` on the command line) chooses the weights a model reads: there are two, the 8-bit
weights (the default, an inference optimisation) and full precision, both computed in bfloat16.

| `precision` | Weights read | Cards | `compile()` |
|---|---|---|---|
| `"auto"`, the default | 8-bit for `dev` and `fast`, full precision for `base` | every CUDA card | refused on the 8-bit weights |
| `"int8"` | 8-bit (`dev` and `fast` only) | every CUDA card | refused |
| `"bf16"` | full precision | 24 GB and larger | yes |

**The 8-bit weights, the default: an inference optimisation.** Each large weight of the transformer and of the text
encoder is stored in one byte with one scale per output row, exact in bfloat16, and widened to bfloat16 one layer at a
time, so any CUDA card runs them. They take half the memory of full precision, which puts the model on a 16 GB card,
for a little more time and a small measured distance from full precision:

| | 8-bit weights (the default) | Full precision |
|---|---|---|
| A model's transformer | 9.2 GB | 18.2 GB |
| Smallest card | 16 GB | 24 GB |
| A prompt on an H100, `dev` / `fast` | 57.6 s / 10.3 s | 53.7 s / 9.6 s |
| Photos a 24 GB card takes | 4 | 3 |
| Pictures | close to full precision: PSNR 29.4 dB (`fast`) and 25.6 dB (`dev`) against it, 16 requests |  |

`precision="auto"` reads them on every card; `model.precision.reason` says what was chosen.
`precision="bf16"` asks for the full weights anywhere.

**`compile()`** compiles the transformer's repeated blocks, for the full-precision weights only. On an H100 a prompt
then takes 43.7 s instead of 53.7 s with `dev` and 8.0 s instead of 9.5 s with `fast` (full precision, measured at an
earlier commit of this package), after a slower first request of each shape. It refuses the 8-bit weights: their
first compiled step ran past 13 minutes on a B300 and past 31 minutes on an RTX 5080 without finishing. So `--compile` takes
`--precision bf16`, and the `fastest` preset loads the full weights.

## Measurements

| GPU | Weights | `dev`, a prompt | `fast`, a prompt | `fast`, most photos | Card's peak | Placement `auto` chose |
|---|---|---|---|---|---|---|
| H100 80 GB | full | 53.7 s | 9.6 s | 20.2 s (4 photos) | 60.9 GiB | everything on the card, whole decode |
| H100 80 GB† | 8-bit | 57.6 s | 10.3 s | 21.3 s (4 photos) | 47.7 GiB | everything on the card, whole decode |
| RTX 5090 32 GB | full | 140 s | 24.6 s | 54.7 s (4 photos) | 28.8 GiB | text encoder parked in host memory, tiled decode |
| RTX 5090 32 GB‡ | 8-bit | 144 s | 24.9 s | 54.8 s (4 photos) | 31.1 GiB | text encoder parked in host memory, whole decode |
| RTX 4090 24 GB | full | 184 s | 31.4 s | 59.4 s (3 photos) | 23.5 GiB | text encoder in host memory, tiled decode; up to 3 photos |
| RTX 4090 24 GB | 8-bit | 191 s | 32.5 s | 69.1 s (4 photos) | 23.3 GiB | everything on the card, tiled decode |
| RTX 3090 24 GB | full | 391 s | 66.1 s | refused | 22.4 GiB | text encoder in host memory, tiled decode; up to 3 photos |
| RTX 3090 24 GB | 8-bit | 402 s | 67.8 s | 149 s (4 photos) | 23.4 GiB | everything on the card, tiled decode |
| RTX 5080 16 GB | full | refused | refused | refused | — | none fits |

† The same 8-bit files, measured at an earlier commit, before 8-bit loading was in the package.

‡ Measured with an earlier plan: the package now plans these weights otherwise on this card (it keeps room for a whole decode at its peak and counts only the 8-bit weights a model loads); not measured yet.

§ RTX 5080 16 GB, 8-bit weights: measured again with the package's current plan on a rented card, with the prompt enhancer on and off: below the table.

Warm seconds of one request at 3200 x 1600, uncompiled, with nothing set by hand and the prompt enhancer off. The
card's peak is the most memory `nvidia-smi` saw during a request. On a 16 GB card, four photographs with the 8-bit
weights ran once with every component offloaded and a tiled decode, 0.02 GiB from the card's limit (at an earlier
commit); `auto` plans no margin that thin and refuses them.

**RTX 5080 16 GB, 8-bit weights**, measured on a rented machine with an AMD EPYC 7663 and 31 GB of memory for the process, with the package's plan (text encoder in host memory, tiled decode): `fast` takes 78 to 88 s for a prompt with the prompt enhancer off and 95 to 140 s with it on; `dev` 364 to 377 s; photographs alone with `fast`: 1 in 97 s, 2 in 71 s, 3 in 91 s; at most 3 photographs (a fourth is refused before any work). The card's peak was 13.9 to 15.5 GiB. The process used 25.0 to 25.5 GiB of system memory when the prompt enhancer rewrote a prompt (on this card the transformer waits in system memory meanwhile) and 9.0 GiB otherwise: plan on 32 GB of system memory, or 16 GB with the enhancer off. Those seconds were measured before a rewritten caption was encoded on the card, while the language model is there; on a B300 capped to the RTX 5080's memory, with the same plan, that took a rewritten request with `fast` from 25 to 33 s to 13 to 18 s (the encoding from 12 s on the processor to under 0.2 s), at the same card peak of 13.8 GiB.

## Limits

- It makes panoramas; it does not edit or repair them. Do not pass a panorama as a photograph to edit it.
- It is weakest at the poles, on small repeated details and people.
- Words asked for in the scene came out whole, spelled exactly and readable in `dev` 8 of 12 (5 of 5 single words, 3 of 7 of two words, read with the previous enhancer) and `fast` 3 of 12 (1 of 5 single words, 2 of 7 of two words, read with the previous enhancer), with the prompt enhancer on: the requests of `tests/data/enhancer-requests.json` that ask for words, one seed each, read by eye. A miss is mostly one letter wrong, missing or doubled, a lost space or word, or a stray letter beside the words. Use `dev` for words, and read them in every panorama.
- Anything the photographs do not show is invented: a panorama is not a record of the real place.

## Layout

```
iris360/
├── names.py          public names and the published variants (PUBLISHED: one line per variant)
├── weights.py        the repository layout: shared parts at the root, a folder per variant; what is downloaded;
│                     where each precision is published (STORAGE)
├── precision.py      what precision= resolves to, and which precisions compile()
├── int8.py           the 8-bit weights: a scale per row, computed in bfloat16; the files decide layers
├── pipeline.py       Iris360Pipeline
├── sample.py         python -m iris360.sample
├── progress.py       the log lines of each phase and of the steps; show() prints them for an application
├── recipe.py         sampling recipes (data) and the model's texts: template, negative prompt, no-people sentence
├── capabilities.py   a variant's capability record and its agreement with a recipe and the frozen parts
├── few_step.py       the call nodes of a few-step model
├── model/            PanoramaModel (base.py), memory controls and planning, where the enhancer writes (writing.py),
│                     the three classes (dev.py)
├── diffusion/        conditioning, guidance, schedule, denoising loop
├── vae/              autoencoder, seamless decoder, photograph encoder
├── text/             the text encoder (cut, or the whole language model), caption composition, and the prompt
│                     enhancer: when it rewrites (enhancer.py), its instructions (instructions.py) and its writer
│                     (writer.py)
├── inputs/           photograph reading and conforming to the supported shapes
└── presets.py        Preset, PRESETS, load
assets/               the README's pictures: moving views and flat images of panoramas, the diagram
demo/app.py           the Gradio app of the Hugging Face Space (dev, then fast, on ZeroGPU)
demo/theme.py         its look: Speridlabs' design tokens as a Gradio theme (style.css for the rest), system fonts
demo/examples/        presets.json: the Space's example requests
examples/             runnable scripts: a warm loop, a batch of photographs, a minimal HTTP worker, a low-memory placement
tests/                CPU-only tests on tiny real modules of the same classes; bit parity with diffusers' pipeline
```

## Checks

```bash
uv sync
uv run ruff format --check . && uv run ruff check .
uv run mypy iris360 tests demo examples
uv run pytest                 # CPU only, no network
```

All of them must pass before a change is merged. The rules live in `pyproject.toml` and are strict: Ruff with
docstrings, annotations, complexity and argument limits, security and exception rules, tests
included, and mypy strict with `@override` on every overriding method. Fix what they find. A `# noqa` names its rule and
says why on the same line, and only where an interface fixes the signature (a callback, a torch override, a
keyword-only option of the public API).

## Rules that keep the outputs right

1. **Recipes are data.** Scales, floors, shifts, widths and texts live in `recipe.py`; model code reads them and
   never hard-codes one. A behaviour that depends on a number gets a recipe field and a check in
   `Recipe.__post_init__`.
2. **The order of floating-point operations in `diffusion/guidance.py` is the reference's.** In bfloat16 the same
   formula written another way gives other numbers. Do not "simplify" those expressions; `tests/test_parity.py`
   and `tests/test_guidance.py` catch most changes, not all.
3. **Precision is fixed per component**: bfloat16 transformer and text encoder, float32 autoencoder. Casting a
   component raises; keep it that way.
4. **One text per encoder call.** bfloat16 kernels are not batch-invariant: batching texts changes their encodings.
5. **No silent fallbacks.** A request the weights do not support raises. Only `precision="auto"` chooses, and
   always the same way: the 8-bit weights where published, full precision for `base`.
   `model.precision.reason` says why. A precision asked for by name is that one or an error.
6. **The capability record is checked before any tensor is read**, against the recipe and against the revision of
   the frozen parts. Do not bypass it to sample weights with a recipe they do not support.
7. **The shared parts are held once.** A variant folder holds only its transformer; the root parts serve every
   variant, and a model that shares them (`share=`) never moves them.
8. **Names live in `names.py`.** Publishing a variant is one line in `PUBLISHED`; its class and recipe must exist.
   The Space offers the variants in `BUDGET` of `demo/app.py`, guidance-distilled ones only.
9. **The 8-bit weights are a stored format, not a runtime option.** A folder with `weights8.json` loads its
   converted layers as `ScaledLinear`, exactly those, and is refused when its marker and tensors disagree;
   `precision=` must match the files, and `compile()` refuses them. Moving the 8-bit
   copy in the model repository is one line of `STORAGE` in `weights.py`.
10. **Memory is planned from measurements.** `model/memory.py` holds each working set with the run it was measured
   on, and `tests/test_memory.py` lists measured runs that completed and that ran out of memory; the plan must fit
   the first and refuse the second. A change that moves memory (another decode, a new phase, other weights) comes
   with new measurements, not a new guess.

Style: Python 3.12, full type hints (mypy strict), Google-style docstrings on every public module, class, function
and method, small modules, no dead code.
