<p align="center"><a href="https://speridlabs.com"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/speridlabs-dark.webp"><img src="assets/speridlabs.webp" width="160" alt="speridlabs"></picture></a></p>

# iris-360

iris-360 Dev is a 9B-parameter open-weights model that turns a prompt, photos, or both into a 360° panorama.

It generates the whole place around you as one 3K equirectangular image; open it in any 360 viewer.

**[Try it for free on the Speridlabs platform](https://app.speridlabs.com/).** [iris-360 Pro](https://app.speridlabs.com/), our
strongest model, edits panoramas, repairs them, takes more photos and generates at higher quality. It is available only
on the platform.

<div align="center">

[![Try it free](https://img.shields.io/badge/Try%20it%20free-Speridlabs%20platform-111111)](https://app.speridlabs.com/)
[![Project page](https://img.shields.io/badge/%F0%9F%8C%90%20Project-Page-1f6feb)](https://speridlabs.com/research/iris-360)
[![Paper](https://img.shields.io/badge/Paper-coming%20soon-lightgrey)](https://speridlabs.com/research/iris-360)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-yellow)](https://huggingface.co/speridlabs/iris-360)
[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-yellow)](https://huggingface.co/spaces/speridlabs/iris-360)
[![Powered by FLUX.2 \[klein\] 9B](https://img.shields.io/badge/Powered%20by-FLUX.2%20%5Bklein%5D%209B-111111)](https://bfl.ai/models/flux-2-klein)
[![License](https://img.shields.io/badge/License-Noncommercial-lightgrey.svg)](LICENSE.md)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)

</div>

<p align="center"><a href="https://huggingface.co/speridlabs/iris-360/blob/main/assets/iris-360-launch.mp4"><img src="assets/iris-360-launch-teaser.webp" width="100%" alt="The first seconds of the iris-360 launch film; the link plays all of it"></a></p>

- **Fast.** `fast` makes a panorama in 10 s on an H100 and in 25 s on an RTX 5090; `dev` in 58 s on an H100.
- **Small.** 9B parameters, with 8-bit weights by default: 9.2 GB a model instead of 18.2 GB, with pictures close to full precision.
- **On the GPU you own.** 16 GB is enough: RTX 5080 (`fast` in 1.6 to 2.3 minutes, `dev` in about 6, with up to 25.5 GiB of system memory), and every larger card (RTX 4090, RTX 3090, RTX 5090 and H100).

<table>
<tr>
<td width="33%" valign="top"><img src="assets/gallery/workshop.webp" width="100%" alt="“A steampunk inventor&#x27;s workshop inside an old brick warehouse. …”"><br><sub>“A steampunk inventor's workshop inside an old brick warehouse. …”</sub></td>
<td width="33%" valign="top"><img src="assets/gallery/storm.webp" width="100%" alt="“an oil painting of a storm at sea seen from the deck of an old sailing ship …”"><br><sub>“an oil painting of a storm at sea seen from the deck of an old sailing ship …”</sub></td>
<td width="33%" valign="top"><img src="assets/gallery/courtyard.webp" width="100%" alt="“Un patio andaluz en una casa antigua de Córdoba, al mediodía. …”"><br><sub>“Un patio andaluz en una casa antigua de Córdoba, al mediodía. …”</sub></td>
</tr>
<tr>
<td width="33%" valign="top"><img src="assets/gallery/bedroom.webp" width="100%" alt="“a cartoon kids bedroom, drawing style, bright colours, a bunk bed and a desk”"><br><sub>“a cartoon kids bedroom, drawing style, bright colours, a bunk bed and a desk”</sub></td>
<td width="33%" valign="top"><img src="assets/gallery/showroom.webp" width="100%" alt="“a showroom for my furniture brand: a bright loft with a grey sofa, an oak dining table for six, two armchairs and a big plant, white walls, concrete floor”"><br><sub>“a showroom for my furniture brand: a bright loft with a grey sofa, an oak dining table for six, two armchairs and a big plant, white walls, concrete floor”</sub></td>
<td width="33%" valign="top"><img src="assets/gallery/tower.webp" width="100%" alt="“A wizard&#x27;s tower room. Shelves of potions on one side, a big telescope by the window, a cauldron in the middle and an owl on a perch.”"><br><sub>“A wizard's tower room. Shelves of potions on one side, a big telescope by the window, a cauldron in the middle and an owl on a perch.”</sub></td>
</tr>
</table>
<p align="center"><sub>All made with iris-360 <code>dev</code>.</sub></p>

<p align="center"><img src="assets/text/text.webp" width="80%" alt="“a quiet back alley with a brick wall painted with the word &quot;DREAM&quot;”"><br>
<sub>It can write short words a prompt asks for, in big letters. “a quiet back alley with a brick wall painted with the word "DREAM"”, iris-360 <code>dev</code>.</sub></p>

## Install

```bash
git clone https://github.com/speridlabs/iris-360.git
cd iris-360
uv sync --no-dev   # Python 3.12, PyTorch 2.13, CUDA 13.0 (NVIDIA driver 580 or newer)
```

`pip install -e .` works too, in a fresh virtual environment: it installs PyTorch 2.13. A plain `uv sync` adds the
tools that run the tests.

## Python API

The pipeline is loaded once and stays in memory: a service keeps it for every request.

```python
from iris360 import Iris360Pipeline

# 8-bit weights by default; precision="bf16" loads the full ones
pipeline = Iris360Pipeline.from_pretrained("speridlabs/iris-360", variant="fast")

pipeline("a quiet alpine lake at dawn, a wooden pier", seed=7).save("lake.png")  # 3200 x 1600, 360 metadata
pipeline(images=["front.jpg", "left.jpg"], seed=7).save("room.png")  # photos alone
pipeline("a fireplace and bookshelves behind me", images=["front.jpg"], seed=7).save("room.jpg", quality=92)
```

- `variant="dev"` for 50 steps, `variant="base"` for the guided model (it takes `cfg` and `negative`).
- `device="auto"` places the model for the card. A request the card can't hold raises `InvalidRequestError` saying
  what fits: return it as a 400.
- On a terminal each phase is printed on stderr as it runs; `IRIS360_QUIET=1` keeps it to warnings.
- One request at a time per pipeline. A running service: the
  [Hugging Face Space](https://huggingface.co/spaces/speridlabs/iris-360), whose app is [`demo/app.py`](demo/app.py).
- [AGENTS.md](AGENTS.md) has the whole API: precisions, memory placements, presets and measurements.

## Inference (CLI)

```bash
uv run python -m iris360.sample --prompt "a quiet alpine lake at dawn, a wooden pier"
uv run python -m iris360.sample --prompt "a quiet alpine lake at dawn" --variant fast
uv run python -m iris360.sample --image front.jpg --image left.jpg --out room.png
uv run python -m iris360.sample --image front.jpg --prompt "a fireplace and bookshelves behind me" --seed 1 2 3
```

| flag | default | |
|---|---|---|
| `--prompt` | none | the place, what's in it, the light |
| `--no-enhance` | off | send the prompt as typed |
| `--image` | none | a photo of the place; repeat it for up to 4 (3 on a 16 GB card) |
| `--variant` | `dev` | `dev`, `fast` or `base` |
| `--precision` | `auto` | 8-bit weights (full for `base`); `bf16` for full precision |
| `--seed` | 0 | one panorama per seed; with several, `-<seed>` is added to the file name |
| `--out` | `panorama.png` | the PNG or JPEG to write |
| `--quality` | 95 for `.jpg` | JPEG quality, 1 to 95 |
| `--weights` | `speridlabs/iris-360` | the model repository, or a local copy of it |
| `--device` | `auto` | `auto` places the model for the card |
| `--quiet` | off | only warnings and errors on stderr |

`--help` lists the rest: steps, guidance for `base`, compilation and memory placements set by hand.

## Prompts

<p align="center"><img src="assets/figures/prompt.webp" width="100%" alt="One prompt that says what is ahead, to the right, behind, to the left, overhead and underfoot, and the panorama it made shown as a cube unfolded, each face with the part of the prompt it shows."></p>
<p align="center"><sub>Panorama by iris-360 <code>dev</code>.</sub></p>

Say what the place is, then what is ahead, to the right, behind, to the left, overhead and underfoot, one sentence
each, with materials, colours and light. With photos, describe what they don't show.

Every prompt is wrapped in the template the models expect, which says that no people are present;
`no_people=False` lifts that. `base` also takes a negative prompt, and its default names the defects of real
captures (visible equipment, a covered or missing region, smearing, a camera tripod) to keep them out of the result.

### Prompt enhancer

Your prompt is first rewritten by direction, the layout the models read best, by the language model already in the
text encoder: on your GPU, with no network and no key. The rewrite keeps what you named, with your own terms, and
imagines the rest of the place around it: where each thing stands, its colours and materials, the light, the hour
and the weather. It is told to write the words you ask to see in the scene large and ahead of you, and to give a
room an open door.

```python
from iris360 import EnhancerConfig, Iris360Pipeline

pipeline = Iris360Pipeline.from_pretrained(
    "speridlabs/iris-360", variant="fast", enhancer=EnhancerConfig(temperature=0.7)
)  # the default; enhancer=None never rewrites
panorama = pipeline("a lighthouse on a rocky island in a storm", seed=7)
print(panorama.prompt.rewritten, panorama.prompt.text)  # the prompt the model received
pipeline("your own long description of the place ...", enhance=False)  # sent as typed
```

- **On by default** for a prompt alone, with every variant.
- **Off** for a prompt with photos: it cannot see them and would write a place of its own where they go, so your
  words are sent as typed (`enhance=True` rewrites them anyway). Off for photos alone, and with `enhance=False` or
  `--no-enhance`.

For fine control of the scene, write a long prompt of your own and turn the enhancer off.

## Model

| | `dev` | `fast` | `base` |
|---|---|---|---|
| Parameters | 9B | 9B | 9B |
| Steps | 50 | 8 | 50 |
| Guidance | in the weights | in the weights | `cfg` and a negative prompt |
| 8-bit weights | 9.2 GB, `Iris-360-dev-int8/` | 9.2 GB, `Iris-360-fast-int8/` | none |
| Full precision | 18.2 GB, `Iris-360-dev/` | 18.2 GB, `Iris-360-fast/` | 18.2 GB, `Iris-360-dev-base/` |

All three take a prompt, up to four photos (three on a 16 GB card), or both, and make a 3200 x 1600 panorama.

<p align="center"><img src="assets/versus/factory.webp" width="100%" alt="Left: dev, 50 steps. Right: fast, 8 steps. Same prompt and seed: “the inside of an abandoned factory taken over by plants”"></p>
<p align="center"><sub>Left: <code>dev</code>, 50 steps. Right: <code>fast</code>, 8 steps. Same prompt and seed: “the inside of an abandoned factory taken over by plants”</sub></p>

## 8-bit weights

`dev` and `fast` load 8-bit weights by default, an inference optimisation: each large weight is stored in 8
bits with one scale per row, half the memory, so the model runs on a 16 GB GPU. The cost: a little more time
per panorama, and pictures a small, measured distance from full precision's. `precision="bf16"` loads the
full weights; `base` has only those.

| | Full precision | 8-bit weights (the default) |
|---|---|---|
| A model's transformer to download | 18.2 GB | 9.2 GB |
| Weights on the GPU, prompt enhancer off | 28.1 GiB | 14.9 GiB |
| Smallest GPU | 24 GB | 16 GB |
| A prompt on an H100, `dev` / `fast` | 53.7 s / 9.6 s | 57.6 s / 10.3 s |
| Against full precision, `dev` / `fast` | the reference | PSNR 25.6 / 29.4 dB, 16 requests |

## How it works

<p align="center"><img src="assets/figures/sphere.webp" width="100%" alt="Left: the sphere of directions around one point, with a camera&#x27;s view ahead. Middle: the same directions as one 2:1 equirectangular image, with that view&#x27;s outline and the outline of the camera tilted up. Right: the view ahead as a normal picture."></p>
<p align="center"><sub>Panorama by iris-360 <code>dev</code>.</sub></p>

<p align="center"><img src="assets/figures/architecture.webp" width="100%" alt="Noise for the panorama, up to four photographs and an optional prompt become tokens of one sequence; the transformer denoises the panorama tokens step by step; a seam-aware decoder returns 3200 x 1600 pixels. Never given to the model: camera pose, field of view, position, depth, mask."></p>

- **One sequence.** Prompt, photos and panorama are tokens of one sequence through one transformer, fine-tuned with
  no layer added.
- **No camera poses.** The first photo goes straight ahead and the rest land where they belong.
- **The edges meet.** It generates past the right edge and decodes across the seam, so left and right close.

## Demo

```bash
uv sync --extra demo
uv run python demo/app.py
IRIS360_WEIGHTS=/models/iris-360 uv run python demo/app.py  # from a local copy
```

The app of the [Hugging Face Space](https://huggingface.co/spaces/speridlabs/iris-360).

Locally it keeps `dev` and `fast` on one card when they fit together: 53 GiB at the peak, measured with four photos. A smaller card holds one at a time, with the 8-bit weights: `fast` first, and the first request after switching loads the other in its place. On an RTX 4090 (24 GB) a prompt with its rewrite takes 52 s with `fast` and 218 s with `dev` at 50 steps, its load included, with 14 GiB held on the card; on a 16 GB card the Python API and the command line are the better fit.

## Evaluation

From a prompt, against other open 360 models: 160 prompts as typed, two seeds each, nothing selected, every model with
its authors' code and settings at its own size. Measured by programs, not by people. An iris-360 model is first in
every measure drawn here.

<p align="center"><img src="assets/figures/evaluation.webp" width="100%" alt="Ten bar charts of the comparison, a row a model: megapixels of a panorama, six quality scores (Q-Align, MUSIQ, CLIP-IQA+, MANIQA, LIQE higher is better; NIQE and BRISQUE lower is better), and the share of panoramas with a visible seam and with a pole defect. An iris-360 model is first in every one."></p>

The quality scores are taken on six views of each panorama; a visible seam and a defect at either pole are counted on
the panorama itself. Five more measures, a model of which picture people pick and four distances to real panoramas,
order the models another way and iris-360 does not lead them: they will be in the paper, which is coming soon.

<details>
<summary>Every number</summary>

| Model | Size | Q-Align ↑ | MUSIQ ↑ | CLIP-IQA+ ↑ | MANIQA ↑ | LIQE ↑ | NIQE ↓ | BRISQUE ↓ | Visible seam ↓ | Pole defects ↓ | Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| HunyuanWorld 1.0 | 2K | 3.73 | 54.6 | 0.554 | 0.358 | 2.25 | 7.49 | 55.7 | 5.0 % | 20.6 % | 9.2 |
| HY-Pano 2.0 | 2K | 3.20 | 49.3 | 0.470 | 0.278 | 1.80 | 6.91 | 49.9 | 1.9 % | 4.1 % | 104.3 |
| HY-Pano 2.0, direct | 2K | 3.20 | 49.9 | 0.459 | 0.256 | 1.74 | 6.59 | 47.2 | 2.8 % | 1.9 % | 64.5 |
| DiT360 | 2K | 3.63 | 55.2 | 0.523 | 0.313 | 1.90 | 5.61 | 42.8 | 66.9 % | 11.2 % | 6.4 |
| Qwen 360 Diffusion | 2K | 2.83 | 45.5 | 0.471 | 0.285 | 1.57 | 7.53 | 52.9 | 3.4 % | 5.9 % | 19.2 |
| SpheRoPE | 2K | 3.46 | 52.0 | 0.503 | 0.286 | 2.11 | 6.18 | 41.4 | 0.6 % | 15.3 % | 84.8 |
| Panova 1.0 | 2K | 3.19 | 49.9 | 0.478 | 0.290 | 1.87 | 6.71 | 48.7 | 2.2 % | 5.3 % | 44.6 |
| Panova 1.0, 8 steps | 2K | 3.24 | 51.1 | 0.484 | 0.307 | 1.92 | 6.81 | 47.9 | 2.2 % | 6.9 % | 4.0 |
| iris-360 `base` | 3K | 4.06 | 67.5 | 0.619 | 0.435 | 3.89 | 3.91 | 24.8 | 0.3 % | 3.1 % | 63.4 |
| iris-360 `dev` | 3K | 4.08 | 67.7 | 0.622 | 0.438 | 3.92 | 3.94 | 24.6 | 1.2 % | 2.8 % | 32.3 |
| iris-360 `fast` | 3K | 4.00 | 67.0 | 0.607 | 0.427 | 3.82 | 3.94 | 24.4 | 1.2 % | 2.8 % | 5.7 |
| [iris-360 Pro](https://app.speridlabs.com/) | 2K | 3.98 | 62.4 | 0.576 | 0.362 | 3.18 | 5.57 | 39.8 | 1.2 % | **0.3 %** | 15.9 |
| [iris-360 Pro](https://app.speridlabs.com/) | 4K | **4.16** | **69.2** | **0.664** | **0.489** | **4.18** | **3.61** | **22.9** | **0.0 %** | 0.9 % | 97.7 |

Seconds: one panorama on the comparison's GPU. `dev`, `fast` and `base` read the prompt as typed here, as every other
model does; [iris-360 Pro](https://app.speridlabs.com/) is listed at two sizes.

</details>

## iris-360 Dev and iris-360 Pro

| | iris-360 Dev (`dev`, `fast`, `base`) | [iris-360 Pro](https://app.speridlabs.com/) |
|---|---|---|
| Size | 3K | up to 8K |
| From a prompt | yes | yes |
| From photos | up to 4 (3 on a 16 GB card) | up to 10 |
| A scene photographed from several positions | yes | yes |
| Edit a panorama from an instruction | no | yes |
| Repair a broken panorama | no | yes |
| Where | open weights, on your GPU; also on the Speridlabs platform | the Speridlabs platform only |

[iris-360 Pro](https://app.speridlabs.com/) is available only on the Speridlabs platform: [try it for free](https://app.speridlabs.com/) and see the
[project page](https://speridlabs.com/research/iris-360). Both pairs below are [iris-360 Pro](https://app.speridlabs.com/), each
starting from a panorama it made from a prompt.

<p align="center"><img src="assets/showcase/patio-night.webp" width="100%" alt="Left: before. Right: “Make it night: warm lanterns light the patio and the sky is dark.”"></p>
<p align="center"><sub>Left: before. Right: “Make it night: warm lanterns light the patio and the sky is dark.”</sub></p>

<p align="center"><img src="assets/showcase/forest-floor.webp" width="100%" alt="Left: the floor hidden under a black disc. Right: repaired."></p>
<p align="center"><sub>Left: the floor hidden under a black disc. Right: repaired.</sub></p>

## Citation

Coming soon. The BibTeX entry will be here when the paper is out.

## Acknowledgements

Powered by [FLUX.2 \[klein\] 9B](https://bfl.ai/models/flux-2-klein) from [Black Forest Labs](https://bfl.ai).

## License

Noncommercial. The weights and the code are under the
[Iris 360 DEV Noncommercial Open Weights License Agreement](LICENSE.md), and the base model's licence
([LICENSE-FLUX.md](LICENSE-FLUX.md)) applies too.

- **Go ahead:** run it, study it, fine-tune it, and share what you build noncommercially, with both licences.
  Testing and evaluating it inside your company is fine.
- **Ask first:** generating images for sale or paid client work, serving end users, hosting it as a service or API,
  putting it in a product, or training a commercial model with it. That needs our written permission
  (contact@speridlabs.com) and any permission the base model's licence requires.
- **Your panoramas:** we claim no ownership and want no credit. Panoramas made within these terms are yours to use,
  sell and license, commercially too. Review or filter them for unlawful or infringing content before you show them,
  and label them as AI-made where the law says so.
- **Never:** military use, surveillance or biometric identification, using someone's likeness without the right to,
  sexual abuse or non-consensual imagery, removing notices, or training a model that replaces ours.
