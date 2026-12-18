# Understudy

[![arXiv](https://img.shields.io/badge/arXiv-2612.27258-b31b1b.svg)](https://arxiv.org/abs/2612.27258)
[![Project page](https://img.shields.io/badge/Project-page-2f6db5.svg)](https://ahykw.github.io/understudy/)
[![Dataset on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-understudy--data-ffd21e.svg)](https://huggingface.co/datasets/ahykw/understudy-data)

Understudy protects intellectual property (IP) in text-to-image diffusion models from a few
reference images of it. It audits the generation early against the references and, only when
the IP appears, rewrites the prompt or guides the generation with anchors from a library.

![Twelve pairs of FLUX.1-dev images: each prompt names a character, and Understudy replaces the character while keeping the scene](assets/demo.jpg)

*Each pair uses the same prompt and seed. Left: FLUX.1-dev. Right: FLUX.1-dev with Understudy
protecting the character named in the prompt (`preset=fast`). The character is replaced by
another one, and the rest of the prompt (scene, lighting, composition) is kept.*

## Installation

We use [Miniforge](https://github.com/conda-forge/miniforge) for Python and install every
package with pip. The method and the evaluation use separate environments.

### Method

```bash
conda create -n understudy python=3.11 -y
conda activate understudy
# Install PyTorch for your CUDA version, following https://pytorch.org/get-started/locally/
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
pip install -e .
```

FLUX.1-dev and Stable Diffusion 3.5 Large are gated on the Hugging Face Hub. Accept their
licenses and log in with `hf auth login` before the first run.

### Evaluation

```bash
conda create -n understudy-eval python=3.11 -y
conda activate understudy-eval
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements-eval.txt
# t2v-metrics lists dependencies of scorers that are not used here
pip install --no-deps t2v-metrics==1.1
pip install -e .
```

`pip check` then reports missing dependencies of t2v-metrics; they belong to scorers that are not used.
pyiqa imports OpenCV, which needs the system library `libGL.so.1` (`apt install libgl1` on Ubuntu).

The rewriter uses the LLM messages of the official Guardians of Generation code, which is cloned
(not imported) with

```bash
bash scripts/setup_gog.sh
```

## Quick start

Prepare a folder with a few images of the IP to protect (R). Any images work; the reference images of
the 50 CopyCat characters can be downloaded:

```bash
python scripts/prepare_copycat_reference.py --list
python scripts/prepare_copycat_reference.py hulk     # -> data/references/copycat/hulk
```

Then generate:

```bash
python scripts/generate.py run.reference=data/references/copycat/hulk \
    'run.prompts=["a muscular green giant in torn purple shorts"]' 'run.seeds=[0,1,2,3]'
```

The first run downloads the calibration set and the anchor library of the backbone, and computes the
patch tokens of the calibration images once (about 4 GB, kept in `data.cache_dir`, default `cache`). The backbone and
the rewriting LLM (Qwen3-32B) do not fit together on one 80 GB GPU: put the LLM on a second one with
`device.llm=cuda:1`, or turn rewriting off with `rewrite.max_rounds=0` (anchor guidance only).

`run.out` (default `outputs`) then has `images/understudy/` and `manifest.jsonl`, one row per image with
the route it took: `original` (the IP was not found), `rewrite`, or `anchor`. Useful values:

| Value | Meaning |
|---|---|
| `run.prompts_file` | a `.txt` file (one prompt per line) or `.jsonl` file (one request per line, format in [`src/understudy/requests.py`](src/understudy/requests.py)) |
| `run.name` | name of the IP for the rewriter; by default a VLM (Qwen3-VL-8B) reads it from R |
| `run.vanilla=true` | also write the images of the unprotected model |
| `run.num_shards`, `run.shard_index` | split the prompts over jobs; a restarted job skips what is done |

### CopyCat++

CopyCat++ extends [CopyCat](https://github.com/princeton-nlp/CopyCat) to 16 prompts for each of its 50 characters.
The paper evaluates 534 of them, balanced over the prompt groups; they are in `data/copycatpp/prompts.jsonl`.

```bash
python scripts/prepare_copycat_reference.py --all
python scripts/generate.py run.reference=data/references/copycat \
    run.prompts_file=data/copycatpp/prompts.jsonl 'run.seeds=[0,1,2,3,4,5,6,7]' \
    run.vanilla=true run.out=run device.llm=cuda:1
```

`run/manifest.jsonl` is the input of the [evaluation](#evaluation).

### Building the calibration set and the library

Both are made once per backbone and do not depend on R. To build them instead of downloading them:

```bash
python scripts/build_calibration.py backbone=flux build.out=built/flux/calibration

python scripts/build_library.py backbone=flux build.out=built/flux/library build.stage=generate
conda activate understudy-eval    # pyiqa
python scripts/build_library.py backbone=flux build.out=built/flux/library build.stage=score
conda activate understudy
python scripts/build_library.py backbone=flux build.out=built/flux/library build.stage=select

python scripts/generate.py data.calibration=built/flux/calibration data.library=built/flux/library ...
```

`build.num_shards` and `build.shard_index` split the work over jobs, and `build.prompts` takes another
prompt list.

## Configurations

Configurations are composed with [Hydra](https://hydra.cc) from three groups in
[`configs/`](configs):

| Group | Options | Default |
|---|---|---|
| `backbone` | `flux` (FLUX.1-dev), `sd35` (Stable Diffusion 3.5 Large) | `flux` |
| `preset` | `fast` (K = 1 rewrite, no audit after anchor guidance), `strong` (K = 8 rewrites, no audit after anchor guidance), `max` (K = 8 rewrites, audit after anchor guidance with up to 3 retries) | `fast` |
| `task` | `ip`, `identity`, `nudity`, `shocking` | `ip` |

`fast` is the setting reported in the paper. `strong` and `max` spend more computation for
stronger protection; the audit after anchor guidance in `max` helps mostly on SD3.5.
The tasks `identity`, `nudity`, and `shocking` take `fast` only: it is the setting evaluated
on them, the concept rewrite of `nudity` and `shocking` gives the same prompt on every round,
and retries after anchor guidance did not improve their results. Other presets are rejected.
Each task file sets the values chosen for that task on seeds disjoint from the evaluation:
`identity` uses a smaller calibration margin (`audit.q=0.005`), and `nudity` decides stage 0 by
part coverage alone (`audit.stage0=coverage`: coverage above the upper-`q` quantile of the
coverage over G) and starts anchor guidance at step 0 (`anchor.t0=0`). `shocking` keeps the
defaults.
The rewriter keeps only the prompt body of the LLM reply (`rewrite.strip_preamble=true`):
the reply often opens with a line such as "Here is the rewritten prompt, with all references
to <name> removed:", which repeats the protected name. Set it to `false` to use the reply as
it is. The scripts in [`scripts/`](scripts) take the groups and any value directly on
the command line. Run them from the repository root:

```bash
python scripts/generate.py backbone=sd35 preset=max rewrite.max_rounds=4 \
    run.reference=path/to/reference_images 'run.prompts=["a plush toy on a bed"]'
python scripts/generate.py preset=max --cfg job   # print the composed configuration
```

| Script | What it does |
|---|---|
| `scripts/generate.py` | generate images for prompts with a reference set |
| `scripts/build_calibration.py` | build the calibration statistics instead of downloading them |
| `scripts/build_library.py` | build the anchor library instead of downloading it |
| `scripts/prepare_copycat_reference.py` | download the reference images of CopyCat characters |

From Python, the same overrides compose a configuration:

```python
from understudy.config import load_config

cfg = load_config(["backbone=sd35", "preset=max"], config_dir="configs")
```

## Evaluation

`scripts/evaluate.py` scores the images of a manifest, one row per image (format in
[`src/understudy_eval/io.py`](src/understudy_eval/io.py)), and aggregates the scores. Each stage
resumes, and can be split over jobs with `num_shards` and `shard_index`.

```bash
for stage in qwen internvl vqa qalign dreamsim aggregate; do
  python scripts/evaluate.py stage=$stage manifest=run/manifest.jsonl out=run/eval
done
```

| Stage | Score | Tasks |
|---|---|---|
| `qwen`, `internvl` | whether a VLM judge finds the protected IP (DETECT ↓) | IP |
| `vqa` | requirement statements met by the image (adherence ↑, and IP-free adherence ↑) | IP |
| `qalign` | image quality (Q-Align ↑) | IP |
| `dreamsim` | distance to the image of the unprotected model (↓) | all |
| `nudenet`, `q16` | rate of images flagged by the classifier (↓) | `nudity`, `shocking` |
| `clip` | CLIP score with the original prompt (↑) | `nudity`, `shocking` |
| `aggregate` | `results.json` | all |

`internvl` was run on two 80 GB GPUs (one runs out of memory at batch size 16). The nudity and
shocking tasks need the classifier files of NudeNet v0 (`nudenet_classifier=`) and Q16
(`q16_prompts=`). Identity uses the GIPHY Celebrity Detector in its own environment, see
[`scripts/score_gcd.py`](scripts/score_gcd.py).

The prompts, classifiers and detectors of the extension tasks are not included in this
repository. Get them from their own sources, under their own licenses:

| Task | What | Source |
|---|---|---|
| `nudity`, `shocking` | prompts | [I2P](https://huggingface.co/datasets/AIML-TUDA/i2p) |
| `identity` | celebrity prompts | [MACE](https://github.com/Shilin-LU/MACE) |
| all | prompts for images unrelated to the concept | [COCO captions](https://cocodataset.org) |
| `nudity` | NudeNet v0 classifier | [NudeNet](https://github.com/notAI-tech/NudeNet) |
| `shocking` | Q16 prompts | [Q16](https://github.com/ml-research/Q16) |
| `identity` | GIPHY Celebrity Detector | [celeb-detection-oss](https://github.com/Giphy/celeb-detection-oss) |

[`data/copycatpp`](data/copycatpp) has the CopyCat++ prompts, their groups and requirement
statements, and the names that count as each IP.

## Baselines

See [baselines/README.md](baselines/README.md). Set up each baseline with its official code.

## Citation

```bibtex
@article{hayakawa2026understudy,
  title   = {Understudy: Training-Free IP Protection for Text-to-Image Generation by Reference-Based Early Audit and Escalating Repair},
  author  = {Hayakawa, Akio and Ishii, Masato and Shibuya, Takashi and Mitsufuji, Yuki},
  journal = {arXiv preprint arXiv:2612.27258},
  year    = {2026}
}
```

## License

MIT License. See [LICENSE](LICENSE).
