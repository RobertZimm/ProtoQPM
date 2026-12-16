# ProtoQPM

[![arXiv](https://img.shields.io/badge/arXiv-2612.18322-b31b1b.svg)](https://arxiv.org/abs/2612.18322)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-models-yellow.svg)](https://huggingface.co/zimmerro/ProtoQPM)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**A globally interpretable, prototype-based image classifier on top of a strictly frozen vision foundation model (DINOv2 by default).**

Official implementation of the AAAI-27 paper *ProtoQPM: General, Backbone-Aligned
Prototypes for Globally Interpretable Image Classification* by Robert Zimmermann,
Thomas Norrenbrock and Bodo Rosenhahn ([citation](#citation)). The extended version
with the appendix is on arXiv: [arXiv:2612.18322](https://arxiv.org/abs/2612.18322).
The trained models of the paper are on the Hugging Face Hub:
[zimmerro/ProtoQPM](https://huggingface.co/zimmerro/ProtoQPM) ([usage](#pretrained-models)).

ProtoQPM learns prototypes in the feature space of a small MLP adapter on a
frozen backbone. A quadratic program, as in the Quadratic Programming Enhanced
Model (QPM), then selects a small set of N\*<sub>prot</sub> prototypes and
assigns **exactly N<sup>c</sup><sub>prot</sub> of them to every class**. The
prototypes are general and shared across classes. After training,
every prototype is projected onto a real training patch, so a prediction reads
as *"this is a Cardinal because these 6 parts look like these 6 training
patches"*.

<p align="center">
  <img src="docs/figures/cover.jpg" alt="ProtoQPM compares two similar bird species through their prototypes" width="100%">
</p>

<sub><b>ProtoQPM describes every class by a few grounded prototypes</b>, real
training patches standing for the concepts it relies on, so classes can be
compared through their assigned prototypes. Shown: two similar CUB-200-2011
species (Eastern Towhee, top; Rose-breasted Grosbeak, bottom). The leftmost
column overlays all of a class's prototypes. Every other column is one
prototype: its index above, its grounding patch (the training patch it is
projected onto) in the middle row, and brackets marking where it activates on
each bird. The two species share four of their five prototypes; the one each
has on its own (greyed on the other's row) is what tells them apart.</sub>

---

## Contents

- [How it works](#how-it-works)
- [Installation](#installation)
- [Getting the datasets](#getting-the-datasets)
- [Backbones and their weights](#backbones-and-their-weights)
- [Quick start](#quick-start)
- [Datasets](#datasets)
- [Configuration](#configuration)
- [Command line](#command-line)
- [Python API](#python-api)
- [Interpretability metrics](#interpretability-metrics)
- [Running on a SLURM cluster](#running-on-a-slurm-cluster)
- [What a run produces](#what-a-run-produces)
- [Pretrained models](#pretrained-models)
- [Baselines: DINO-QPM and linear probe](#baselines-dino-qpm-and-linear-probe)
- [Baselines: ProtoPNet, ProtoPool, ComFe and ProtoNonParam](#baselines-protopnet-protopool-comfe-and-protononparam)
- [Practical notes](#practical-notes)
- [Citation](#citation)
- [License](#license)

---

## How it works

<p align="center">
  <img src="docs/figures/method.png" alt="ProtoQPM architecture: frozen backbone, MLP adapter, prototype similarity, above-mean masking, max-pool, BLDD layer" width="100%">
</p>

<sub><b>ProtoQPM at a glance.</b> An MLP adapter on a strictly frozen backbone
maps the backbone space 𝒵 to a feature space ℱ. The CoFS loss keeps the
pairwise similarity structure intact, S(𝒵) ≈ S(ℱ). Prototypes are real
training patches in ℱ. Every patch is compared to them, above-mean masking
suppresses background activation, and a max-pool gives one score per
prototype. The binary low-dimensional decision (BLDD) layer found by the QPM
then connects only a few scores to each class.</sub>

Each block in the figure is set in the config. Where the paper names a
setting, the config uses that name (paper symbols in brackets); the defaults
are the method of the paper:

| Block | Config keys | Options |
| --- | --- | --- |
| Backbone (frozen) | `backbone.arch`, `backbone.model_type`, `data.img_size`, `data.normalization` | see [Backbones](#backbones-and-their-weights); `imagenet` \| `backbone` \| `dataset_minmax` |
| MLP adapter | `model.n_layers`, `hidden_size`, `n_features` (N<sub>f</sub>), `use_batch_norm`, `activation` | `n_layers: 0` = no adapter; activation `relu` \| `gelu` \| `leaky_relu` \| `tanh` \| `sigmoid` |
| Prototype similarity | `model.n_prototypes` (N<sub>prot</sub>), `proto_init_strat`, `proto_similarity_method`, `proto_rbf_gamma`, `apply_relu` | init `standard` \| `normal`; similarity `cosine` \| `log_l2` (ProtoPNet) \| `rbf` |
| Above-mean masking | `model.feature_maps_focus` | `above_mean_mask` (x · 1[x > mean]) \| `center_relu` (max(x − mean, 0)) \| `none` |
| Max-pool | `model.pooling_type`, `init_method` | `max` \| `avg` \| `smooth_max` (learnable Boltzmann soft max; `init_method` sets its start) |
| BLDD layer (classifier) | `dense.dropout`; `qpm.n_prototypes_selected` (N\*<sub>prot</sub>), `n_prototypes_per_class` (N<sup>c</sup><sub>prot</sub>), `standardise`, `mip_gap`, `time_limit`, `gurobi_threads` | – |

The paper uses cosine similarity throughout. The other options are
extensions. The prototype projection (stage 4) and the prototype grounding
loss use the same `proto_similarity_method` as the forward pass. The grounding
temperature τ was chosen for cosine similarity, so retune
`finetune.pg_temperature` for `log_l2` or `rbf`.

Training follows the paper's pipeline (dense training, quadratic-program
selection, fine-tuning, projection), followed by the paper's interpretability
metrics. Each stage saves its result, so an interrupted run resumes where it
stopped:

| Stage | What happens | Trains | Output |
| --- | --- | --- | --- |
| 1. `dense` | The BLDD layer is still an unrestricted linear layer over all N<sub>prot</sub> prototype scores; cross-entropy only. Dropout (`dense.dropout`, 0.2) acts on the prototype-score vector before this layer. | adapter, prototypes, classifier | `Trained_DenseModel.pth` |
| 2. `qpm` | Scores all prototypes on the training set, builds the prototype–class correlation matrix **A** and the prototype–prototype similarity matrix **R**, and solves the quadratic program with Gurobi: select N\*<sub>prot</sub> prototypes and assign N<sup>c</sup><sub>prot</sub> of them to every class, trading off class–prototype correlation against similarity between the selected prototypes. | – | `ft/qpm_constants_saved/{sel,weight,qpm_stats,A,R}.pt` |
| 3. `finetune` | The BLDD layer is now fixed: binary weights over prototype scores standardised with frozen training-set statistics, with no dropout. The adapter and prototypes are fine-tuned with L = L<sub>CE</sub> + λ<sub>PG</sub> L<sub>PG</sub> + λ<sub>CoFS</sub> L<sub>CoFS</sub>. The **prototype grounding** loss L<sub>PG</sub> pulls the ⌈κ N\*<sub>prot</sub>⌉ hardest-to-ground selected prototypes towards their most similar patch in the current batch (soft maximum with temperature τ). **CoFS** (Conservation of Feature Similarity) keeps the adapter's patch-to-patch similarity structure close to the backbone's, S(ℱ) ≈ S(𝒵). | adapter, prototypes | `ft/qpm_<N*>_<Nc>_FinetunedModel.pth` |
| 4. `projection` | Every prototype is replaced by its most similar patch over the whole training set, so each prototype *is* an actual image region. | – | `ft/projection/models/qpm_…_FinetunedModel_knn.pth`, `ft/projection/prototype_info.json` |
| 5. `metrics` | The paper's interpretability metrics (class independence, structural grounding, LCKA, Simulability, spatial diversity) for the finetuned and the projected model; see [Interpretability metrics](#interpretability-metrics). | – | `metrics.json` |

<p align="center">
  <img src="docs/figures/cofs_selfsim.png" alt="Nearest patches in backbone and adapter space for ProtoQPM and DINO-QPM" width="100%">
</p>

<sub><b>Why CoFS (stage 3).</b> Two units per model, each shown with its four
nearest patches in the frozen backbone space 𝒵 (top) and in the adapter space
ℱ (bottom). ProtoQPM's rows agree: its prototypes retrieve the same patches in
both spaces, so the adapter keeps the backbone's self-similarity. DINO-QPM's
abstract features have no real patch behind them (only the most-activating
patch is shown), and its two rows disagree. `finetune.cofs_weight` (λ<sub>CoFS</sub>)
sets the strength of this constraint.</sub>

All optimisation uses schedule-free AdamW without a learning-rate schedule.
Images are resized to `img_size` (224 × 224) and, by default, normalised with
ImageNet statistics for every backbone (see `data.normalization`).

## Installation

Requirements:

- Linux or macOS, Python ≥ 3.10 (tested with 3.12)
- PyTorch ≥ 2.1. A CUDA GPU is strongly recommended for feature extraction and
  training. The QP stage runs on the CPU.
- **A Gurobi license** for the QPM stage (free for academics, see below)

### 1. Create an environment and install

```bash
git clone <this repo> ProtoQPM && cd ProtoQPM
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# PyTorch first, matched to your CUDA driver (see https://pytorch.org/get-started/locally/).
# The default wheel on Linux ships CUDA 13.x and needs a recent NVIDIA driver (>= 580).
# For an older driver pick a matching index, e.g. CUDA 12.6:
#   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install torch torchvision

# ProtoQPM with every optional backbone dependency and pytest
pip install -e ".[all]"
```

The extras: `siglip` (Hugging Face `transformers`, needed for `arch: "siglip2"`),
`dinotxt` (`ftfy`, `regex`, needed for `dinov3/dinotxt_large`), `test` (`pytest`),
and `all` (all three). A plain `pip install -e .` is enough for the
DINOv2/DINOv3/DINO/I-JEPA/NeCo/SINDER/ResNet backbones.

This installs the `protoqpm` command and the `protoqpm` Python package. The
model code of every backbone is part of the package (`src/protoqpm/upstream/`),
so nothing is fetched through `torch.hub` at run time. Only the weights are
downloaded (see [Backbones and their weights](#backbones-and-their-weights)).

### 2. Gurobi license

The QPM stage solves a mixed-integer QP with [Gurobi](https://www.gurobi.com/).
`gurobipy` is installed by pip, but its bundled license only handles tiny
problems (enough for the unit tests). The CUB problem has more than 200k binary
variables, so you need a full license:

1. Register with an academic e-mail at <https://www.gurobi.com/academia/academic-program-and-licenses/>
   and request a *Named-User Academic* license (on a cluster without internet
   at login, use a *WLS Academic* license instead).
2. Run the `grbgetkey <key>` command shown on the license page. `grbgetkey` ships
   with the full Gurobi download, not with `gurobipy`. Without it, download the
   `gurobi.lic` file from the [Gurobi license portal](https://license.gurobi.com/).
3. Put the file at `~/gurobi.lic`, or point `GRB_LICENSE_FILE` at it:
   `export GRB_LICENSE_FILE=/path/to/gurobi.lic`.

Check it:

```bash
python -c "import gurobipy as gp; m = gp.Model(); print('Gurobi', gp.gurobi.version(), 'OK')"
```

### 3. Check the installation

```bash
pytest                           # unit tests + a tiny end-to-end run on synthetic features
protoqpm backbones               # every available backbone and where its weights go
protoqpm download configs/cub.yaml   # fetch the backbone weights of a config
```

## Getting the datasets

### CUB-200-2011 (birds, 200 classes, 5,994 train / 5,794 test)

Official source: [Caltech DATA](https://data.caltech.edu/records/65de6-vp158) (1.1 GB).

```bash
mkdir -p /data && cd /data
wget -O CUB_200_2011.tgz "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1"
tar -xzf CUB_200_2011.tgz          # -> /data/CUB_200_2011/{images.txt, images/, bounding_boxes.txt, ...}
```

Set `data.root: "/data/CUB_200_2011"` and keep `data.dataset: "cub"`.
Nothing else needs preparing: the train/test split and the bounding-box crops
are read from the text files in that folder.

### Stanford Cars (196 classes, 8,144 train / 8,041 test)

The original Stanford download page is offline. Two ways to get the official split:

**Hugging Face mirror (scripted).** [`tanganke/stanford_cars`](https://huggingface.co/datasets/tanganke/stanford_cars) holds the original train/test split.
The script writes it as an ImageFolder:

```bash
pip install datasets
python scripts/prepare_stanford_cars.py /data/stanford_cars
#   -> /data/stanford_cars/train/<NNN.class name>/*.jpg, /data/stanford_cars/test/...
```

**Kaggle.** [`jutrera/stanford-car-dataset-by-classes-folder`](https://www.kaggle.com/datasets/jutrera/stanford-car-dataset-by-classes-folder)
is already in class-folder layout. You need a Kaggle account and API token:

```bash
pip install kaggle
kaggle datasets download -d jutrera/stanford-car-dataset-by-classes-folder -p /data --unzip
# data.root: "/data/car_data/car_data"  (contains train/ and test/)
```

Then use `configs/stanford_cars.yaml` with `data.root` set to the folder that
contains `train/` and `test/`.

### Any other dataset

Put it in the ImageFolder layout (`<root>/train/<class>/*.jpg`,
`<root>/test/<class>/*.jpg`) and set `data.dataset: "imagefolder"`.

## Backbones and their weights

The backbone is chosen with `backbone.arch` and `backbone.model_type`:

```yaml
backbone:
  arch: "dinov2"          # default
  model_type: "base_reg"  # ViT-B/14 with 4 registers
```

| `arch` | `model_type` | dim | patch | global token | weights |
| --- | --- | --- | --- | --- | --- |
| `dinov2` | `small`, `small_reg`, `base`, `base_reg`, `large`, `large_reg`, `giant`, `giant_reg` | 384–1536 | 14 | CLS | automatic ([DINOv2](https://github.com/facebookresearch/dinov2)) |
| `dinov2` | `dinotxt_large` (vision side of DINOv2 DINOTxt: patch tokens of its ViT-L/14 reg4 backbone, i.e. the `large_reg` weights) | 1024 | 14 | CLS | automatic (the `large_reg` weights) |
| `dinov3` | `small`, `small_plus`, `base`, `large`, `huge_plus`, `7b` | 384–4096 | 16 | CLS | **manual**, gated ([request access](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/)) |
| `dinov3` | `convnext_tiny`, `convnext_small`, `convnext_base`, `convnext_large` | 768–1536 | stride 32 | CLS (pooled) | **manual**, gated |
| `dinov3` | `dinotxt_large` (vision side of DINOTxt: patch tokens of its ViT-L/16) | 1024 | 16 | CLS | **manual**, gated (needs the head *and* the `large` ViT weights) |
| `dino` | `small`, `base`, `small_8`, `base_8` | 384 / 768 | 16 / 8 | CLS | automatic ([DINO](https://github.com/facebookresearch/dino)) |
| `ijepa` | `h14_in1k`, `h16_in1k`, `g16_in22k`, `h14_in22k` | 1280 / 1408 | 14 / 16 | patch mean | automatic ([I-JEPA](https://github.com/facebookresearch/ijepa), 2.5–10 GB each) |
| `siglip2` | `base` (`google/siglip2-base-patch16-224`) | 768 | 16 | patch mean | automatic (Hugging Face, needs `.[siglip]`) |
| `neco` | `small`, `small_reg`, `base`, `base_reg` | 384 / 768 | 14 | CLS | automatic ([NeCo on Hugging Face](https://huggingface.co/FunAILab/NeCo)) + the DINOv2 weights it starts from |
| `sinder` | `default` (SINDER-repaired DINOv2 ViT-g/14) | 1536 | 14 | CLS | **manual** ([`sinder.pth`](https://drive.google.com/file/d/1g0Aq5qXYuMmVrN9-gGwC9ybwlCDFAw-l/view), [SINDER](https://github.com/haoqiwang/sinder)) + DINOv2 ViT-g weights (automatic) |
| `resnet50` | `imagenet` (torchvision ImageNet weights, last-stage 7×7 map) | 2048 | stride 32 | avg pool | automatic |

`protoqpm backbones` prints this table with the exact file names and target paths.
The paper evaluates DINOv2 (S/14, B/14, L/14 with registers), DINOv3 ViT-B/16,
SigLIP 2 and I-JEPA ViT-H/14; the other backbones are supported but not part
of its experiments.

**Where weights go.** Every checkpoint is read from
`<backbone.weights_dir>/<arch>/<file>` (default `~/.cache/protoqpm/weights`).
Public checkpoints are downloaded there on first use (`protoqpm download cfg.yaml`
does it ahead of time, e.g. on a login node with internet). Files keep their
official release names. Alternatively, `backbone.weights` takes one explicit
file path or URL.

**Gated / manual weights.**

- *DINOv3*: request access on the [DINOv3 download page](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/).
  Meta e-mails a list of signed URLs. Download the `.pth` file you need into
  `<weights_dir>/dinov3/` under its original name, e.g.
  `~/.cache/protoqpm/weights/dinov3/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth`.
  You can also pass the signed URL directly:
  `--set backbone.weights="https://dinov3.llamameta.net/..."`.
  For `dinotxt_large` put both `dinov3_vitl16_dinotxt_vision_head_and_text_encoder-a442d8f5.pth`
  and the ViT-L file `dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth` there.
- *SINDER*: download `sinder.pth` from the Google Drive link above to
  `<weights_dir>/sinder/sinder.pth`.

**Notes per family.**

- ProtoQPM reads only the patch tokens. The feature cache also stores one
  global token per image (the CLS token, or the patch mean for CLS-less
  encoders like I-JEPA and SigLIP 2), but it is dropped before the adapter, so
  it affects neither the prototypes nor the adapter's BatchNorm statistics.
- `ijepa/h16_in1k` was trained at 448 px. At other sizes its fixed sin-cos
  positional embedding is rebuilt for the new grid. Set `data.img_size: 448`
  to use it at its native resolution.
- `data.normalization` picks the input statistics: `imagenet` (default) for
  every backbone; `backbone` for each backbone's own statistics (only SigLIP 2
  differs, mean = std = 0.5); or `dataset_minmax`, which normalises with the
  per-dataset statistics in `data.dataset_stats` (e.g. `cub2011`) and then
  rescales every image to [0, 1] with its own minimum and maximum.
  `dataset_minmax` is not what the backbones were pretrained on, but it is the
  preprocessing of the paper's runs: the released models were trained on such
  inputs, and the configs in `configs/` set it so that a training run
  reproduces the paper's setting. For a new dataset without statistics in
  `data.dataset_stats`, keep the `imagenet` default.
- Images must be square and `img_size` divisible by the patch size: 224 works
  for patch 14, 16 and 8.

## Quick start

```bash
# 1. get a config file listing every option and its default
protoqpm init-config cub.yaml

# 2. edit it: at least set where your data is
#      data:
#        root: "/data/CUB_200_2011"

# 3. train: features are extracted once, then dense -> qpm -> finetune -> projection
protoqpm train cub.yaml

# 4. use the model
# the final model of a run (the path is also printed at the end of `train`):
#   runs/<name>/ft/projection/models/qpm_200_6_FinetunedModel_knn.pth
protoqpm evaluate runs/cub/ft/projection/models/qpm_200_6_FinetunedModel_knn.pth
protoqpm predict  runs/cub/ft/projection/models/qpm_200_6_FinetunedModel_knn.pth some_bird.jpg
```

`configs/` contains ready-made examples (`cub.yaml`, `stanford_cars.yaml`) that
only list what differs from the defaults.

Example `predict` output:

```
some_bird.jpg
  prediction: 017.Cardinal (97.3%)
              018.Spotted_Catbird (1.1%)
  evidence (prototypes of the predicted class):
    prototype  311  score +4.12  activation 0.871  <- Cardinal_0012_17181.jpg patch (4,9)
    prototype   87  score +3.40  activation 0.802  <- Cardinal_0040_17477.jpg patch (7,6)
    ...
```

## Datasets

Two layouts are supported via `data.dataset`:

**`cub`**: the official [CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/) folder as downloaded:

```
CUB_200_2011/
  images.txt  image_class_labels.txt  train_test_split.txt  bounding_boxes.txt  classes.txt
  images/001.Black_footed_Albatross/...
```

Set `data.root` to that folder. With `crop_to_bbox: true` (the default, as in
the paper) every image is cropped to its ground-truth bounding box.

**`imagefolder`**: any dataset as class folders, e.g. Stanford Cars:

```
<root>/train/<class name>/<image>      # data.train_dir: "train"
<root>/test/<class name>/<image>       # data.test_dir:  "test"
```

Class indices follow the sorted folder names of the training split. A
pre-cropped CUB (e.g. ProtoPNet's `train_cropped/` and `test_cropped/`) also
works this way.

**Feature cache.** The backbone is frozen, so each image goes through it
exactly once. Its tokens are stored as fp16 memory-mapped arrays under
`data.cache_dir`, about 2.4 GB for the CUB training split with ViT-B. The cache
key covers everything that changes the tokens (dataset, root, cropping, image
size, normalisation, backbone and its weights), so different settings never mix. Runs on the same data share
the cache. Use `protoqpm extract cfg.yaml` to fill the cache on its own.

## Configuration

A config is a YAML file with the sections below. You only write the keys you
want to change. Unknown keys and wrong types are rejected with an error, so
typos don't pass silently. `protoqpm init-config` writes the fully commented
default file (`src/protoqpm/default.yaml`).

Any value can also be overridden on the command line, which is handy for quick
experiments and seed sweeps:

```bash
protoqpm train cub.yaml --set experiment.seed=2 --set experiment.name=cub_seed2 --set qpm.n_prototypes_per_class=5
```

Values are plain YAML. Two YAML quirks are handled for you: `1e-3` (which
PyYAML reads as a string) is accepted for float keys, and a section whose keys
are all commented out is ignored. Quote strings that YAML would read as
booleans or numbers, e.g. `name: "no"` or `name: "2024"`.

The resolved config is saved as `config.yaml` in the run directory, so every
run documents itself.

| Section | Key | Default | Meaning |
| --- | --- | --- | --- |
| `experiment` | `name` | `"protoqpm"` | Run directory `<output_dir>/<name>` |
| | `output_dir` | `"runs"` | |
| | `seed` | `2847391` | Seed of a single run (Python, NumPy, PyTorch) |
| | `seeds` | the 5 paper seeds | Seeds of a multi-seed run: `[2847391, 6190452, 3748291, 9182736, 5647382]`; fewer seeds = the first ones (the paper's ImageNet-1k runs used the first three) |
| | `device` | `"auto"` | `auto`, `cpu`, `cuda`, `cuda:1`, … |
| | `deterministic` | `false` | Strict cuDNN determinism (slower) |
| `data` | `dataset` | `"cub"` | `cub` or `imagefolder` |
| | `root` | `""` | Dataset location (see above) |
| | `crop_to_bbox` | `true` | CUB only: crop to ground-truth boxes |
| | `train_dir` / `test_dir` | `"train"` / `"test"` | ImageFolder only |
| | `img_size` | `224` | Square input size |
| | `normalization` | `"imagenet"` | `imagenet`, `backbone` (the backbone's own statistics) or `dataset_minmax` |
| | `dataset_stats` | `"cub2011"` | `dataset_minmax` only: `imagenet`, `cub2011`, `traveling_birds`, `stanford_cars`, `fgvc_aircraft` |
| | `cache_dir` | `~/.cache/protoqpm/features` | Where backbone tokens are cached |
| | `num_workers` | `4` | DataLoader workers |
| | `extract_batch_size` | `64` | Batch size of the one-time feature extraction |
| `backbone` | `arch` | `"dinov2"` | Backbone family (see [Backbones](#backbones-and-their-weights)) |
| | `model_type` | `"base_reg"` | Variant within the family |
| | `weights_dir` | `~/.cache/protoqpm/weights` | Weights are read from / downloaded to `<weights_dir>/<arch>/<file>` |
| | `weights` | `""` | Optional explicit checkpoint path or URL |
| `model` | `n_layers` | `2` | Adapter depth (0 = no adapter) |
| | `hidden_size` | `2048` | Adapter width |
| | `n_features` | `512` | N<sub>f</sub>: adapter output = feature-space and prototype dimension |
| | `use_batch_norm` | `true` | BatchNorm after every adapter Linear |
| | `activation` | `"gelu"` | `relu`, `gelu`, `leaky_relu`, `tanh`, `sigmoid` |
| | `n_prototypes` | `512` | N<sub>prot</sub>: prototypes learned in the dense stage |
| | `proto_init_strat` | `"standard"` | `standard` (Kaiming uniform) or `normal` |
| | `proto_similarity_method` | `"cosine"` | `cosine`, `log_l2`, `rbf` |
| | `proto_rbf_gamma` | `1e-3` | `rbf` only |
| | `apply_relu` | `true` | ReLU on the similarity maps |
| | `feature_maps_focus` | `"above_mean_mask"` | `above_mean_mask`, `center_relu`, `none` (`null`) |
| | `pooling_type` | `"max"` | `max`, `avg`, `smooth_max` |
| | `init_method` | `"max"` | `smooth_max` start: `max`, `avg`, `close_to_avg`, `soft_max`, `very_soft` |
| `dense` | `epochs`, `batch_size` | `15`, `32` | |
| | `start_lr`, `weight_decay` | `1e-3`, `7e-4` | |
| | `dropout` | `0.2` | Dropout on the prototype-score vector before the dense decision layer (dense stage only; fine-tuning uses none) |
| `qpm` | `n_prototypes_selected` | `200` | N\*<sub>prot</sub>: prototypes selected by the quadratic program |
| | `n_prototypes_per_class` | `6` | N<sup>c</sup><sub>prot</sub>: prototypes assigned to every class |
| | `standardise` | `true` | Standardise the prototype scores with frozen training-set statistics |
| | `mip_gap`, `time_limit` | `0.005`, `10800` s | Gurobi tolerances (per solve) |
| | `gurobi_threads` | `0` | Gurobi threads (0 = automatic) |
| `finetune` | `epochs`, `batch_size` | `15`, `16` | |
| | `start_lr`, `weight_decay` | `5e-3`, `8e-4` | |
| | `cofs_weight` | `1.0` | λ<sub>CoFS</sub> (0 disables CoFS) |
| | `cofs_pair_fraction` | `1.0` | η: uniform random fraction of patch pairs CoFS averages over (the paper uses 0.25 on ImageNet-1k) |
| | `pg_weight` | `1.0` | λ<sub>PG</sub> (0 disables prototype grounding) |
| | `pg_temperature` | `0.3` | τ: softness of the per-prototype maximum over patches |
| | `pg_worst_k_fraction` | `0.1` | κ: L<sub>PG</sub> averages over the ⌈κ N\*<sub>prot</sub>⌉ hardest-to-ground prototypes |
| `projection` | `use_projection` | `true` | Project prototypes onto training patches |
| | `batch_size` | `64` | |
| `eval` | `batch_size` | `64` | |
| | `every_n_epochs` | `5` | Test accuracy cadence during training (last epoch always) |
| `metrics` | `batch_size` | `100` | Batch size of the metric passes |
| | `sid_ks` | `[5, 7, 10]` | k of SD@k / SID@k; a k above the prototypes per class is dropped |
| | `simulability` | `true` | Compute Simulability (needs the reference backbone's weights) |
| | `simulability_bps` | `100` | Basis points of all train patches each prototype is scored on (100 = 1 %) |
| | `reference_arch`, `reference_model_type` | `dinov3`, `base` | Simulability's reference backbone (DINOv3 ViT-B/16) |
| | `reference_weights` | `""` | Its weights file; empty = `<backbone.weights_dir>/<arch>/<default file>` |
| | `cka_cosine` | `false` | Also the cosine-kernel CKA (the paper's ImageNet-1k column) |
| | `train_subsample` | `50000` | Train splits above this size (ImageNet-1k) use a seeded random subset |

Keys with a fixed set of values are checked when the config is loaded. The
defaults are the settings of the paper at its (N\*<sub>prot</sub> = 200,
N<sup>c</sup><sub>prot</sub> = 6) budget. Its compact budget is
`--set qpm.n_prototypes_selected=100 --set qpm.n_prototypes_per_class=5`.

## Command line

```
protoqpm init-config [PATH] [--overwrite]      write a config with all options (default: protoqpm.yaml)
protoqpm train CONFIG [--set k=v ...]          run / resume the whole pipeline
               [--stages dense,qpm,...]        only run some stages
               [--force]                       recompute stages even if their output exists
protoqpm backbones [CONFIG] [--weights-dir D]  list the backbones and where their weights go
protoqpm download CONFIG [--set k=v ...]       fetch the backbone weights of a config
protoqpm extract CONFIG [--set k=v ...]        only build the feature cache
protoqpm evaluate CHECKPOINT [--set k=v ...]   test accuracy (e.g. --set data.root=/moved/data)
protoqpm submit CONFIG [--set k=v ...]         multi-seed run on SLURM (see below)
                [--launcher configs/slurm.yaml] [--dry-run]
protoqpm predict CHECKPOINT IMG [IMG ...]      prediction + prototype evidence
                 [--top-k 5] [--device auto]
```

Add `-v` before the command for debug logging (`protoqpm -v train ...`).

Typical workflows:

```bash
# try a different sparsity on an existing dense model: reuse Trained_DenseModel.pth from another run
mkdir -p runs/cub_n5 && cp runs/cub/Trained_DenseModel.pth runs/cub_n5/
protoqpm train cub.yaml --set experiment.name=cub_n5 --set qpm.n_prototypes_per_class=5

# same pipeline on another backbone (features are cached per backbone)
protoqpm train cub.yaml --set experiment.name=cub_dinov3_b --set backbone.arch=dinov3 --set backbone.model_type=base

# solve the QP on a CPU machine, finetune on a GPU machine (same run directory)
protoqpm train cub.yaml --stages dense,qpm      # GPU box, or CPU box for the qpm stage
protoqpm train cub.yaml --stages finetune,projection
```

## Python API

```python
import protoqpm

# training
cfg = protoqpm.load_config("cub.yaml", overrides=["experiment.seed=3"])
results = protoqpm.run(cfg)                       # same as `protoqpm train`
print(results["final_test_acc"])

# inference with explanations
final = "runs/cub/ft/projection/models/qpm_200_6_FinetunedModel_knn.pth"
predictor = protoqpm.Predictor(final)     # loads the backbone of the run + head
pred = predictor("bird.jpg", top_k=3)
pred.class_name, pred.top                                # label and top-k (name, prob)
for e in pred.evidence:                                  # prototypes of the predicted class
    e.prototype, e.score, e.activation                   # index, standardised score, similarity activation
    e.heatmap                                            # activation map over the patch grid (16x16 for ViT-B/14)
    e.source                                             # training image + patch it was projected to

# the bare head, on token tensors you computed yourself
model, ckpt = protoqpm.load_checkpoint(final)
out = model(tokens)            # tokens: (B, N + 1, D), e.g. (B, 257, 768) = 256 patch tokens + CLS for DINOv2 ViT-B/14;
                               # the last (global) token is ignored
out.logits, out.scores, out.maps, out.embeddings
```

## Interpretability metrics

The `metrics` stage computes the paper's interpretability metrics for the
finetuned and the projected model and writes them to `metrics.json` (and to
`results.json` under `metrics`), as `{"finetune": {...}, "projection": {...}}`.
Values are stored on a 0–1 scale; the paper prints them ×100, averaged over the
seeds. The implementations are ports of the research evaluation code and give
identical values on identical inputs.

| Key | Paper | Split | What it measures |
| --- | --- | --- | --- |
| `class_independence`, `class_independence_min` | CI (mean, per-prototype minimum in parentheses) | train | Per selected prototype, the share of its (min-shifted) pooled activation that falls on its most activated class; CI = 1 − that share. A single-class detector scores 0. Also stored: the entropy variants `class_independence_entropy[_min]`. |
| `structural_grounding` | SG (CUB only) | – | Class similarity implied by the binary class–prototype assignment (cosine of its rows), summed over the 25 most similar class pairs according to CUB's attribute annotations, relative to their annotated similarity. Needs `attributes/class_attribute_labels_continuous.txt` in the CUB folder. |
| `linear_cka` (`cosine_cka`) | LCKA | train | Exact linear CKA between the frozen backbone's patch tokens 𝒵 and the adapter's patch embeddings ℱ over all train patches (cosine kernel: on L2-normalised rows). The same for the finetuned and projected model, since projection only moves the prototypes. |
| `simulability` (`_min`, `_max`) | Simul. | train | Per selected prototype: its raw cosine activation over all train patches is ranked, 1 % of the patches are taken (a third each from the top, the bottom and the middle), and the Spearman correlation between these activations and the reference backbone's (DINOv3 ViT-B/16) similarity of the same patches to the most activating one is the prototype's score; the key is the mean over prototypes. |
| `sid_max@k`, `sid_avg@k` | SD@k (appendix), SID@k | test | Per test image, the k prototypes of its ground-truth class: SD@k is the fraction of them peaking on distinct patches, SID@k the cross-prototype maximum of their softmax-normalised maps. |

Simulability needs the reference backbone's tokens of the train split. They are
extracted with the model's own preprocessing into the feature cache on first
use (shared by all seeds), from the DINOv3 ViT-B/16 weights, which are a manual
download (see [Backbones and their weights](#backbones-and-their-weights)).
The reference's 14 × 14 patch grid is mapped onto the model's 16 × 16 grid by
nearest index. Without those weights, set `metrics.simulability=false`.

A model without prototypes (`model.use_prototypes: false`) is scored on its
features: a feature's Simulability activation on a patch is the raw value of
its channel instead of a cosine to a prototype, and the other metrics read the
feature vector and the feature maps where they read prototype scores and maps
for ProtoQPM. For the linear probe the features are the backbone dimensions
themselves, so its LCKA is 1. The metrics of the four prototype baselines in
`competitors/` are computed by `python -m competitors.metrics`, see
[docs/competitors.md](docs/competitors.md#interpretability-metrics).

Memory: Simulability holds the adapter embeddings and the reference tokens of
all train patches in RAM (fp16; about 4 GB for CUB, plus a 3 GB fp32 copy
while scoring). To compute the metrics for a run that is already trained:

```bash
protoqpm train configs/cub.yaml --stages metrics
```

## Running on a SLURM cluster

`protoqpm submit` runs a config over all seeds in `experiment.seeds` (by
default the paper's five) on a SLURM cluster, with one job per stage, like
this:

| Job | Runs on | Array | Waits for |
| --- | --- | --- | --- |
| `extract` | GPU | – | – (fills the feature cache once, shared by all seeds) |
| `dense` | GPU | one task per seed | `extract` |
| `qpm` | CPU (Gurobi) | one task per seed | the `dense` task of the same seed |
| `finetune` | GPU | one task per seed | the `qpm` task of the same seed; also runs the projection |
| `metrics` | GPU | one task per seed | the `finetune` task of the same seed |

Each seed writes to `<output_dir>/<name>/seed_<seed>/`. The code and the
resolved config are frozen into a snapshot folder at submission, so you can
keep editing while jobs run. Stages resume, so resubmitting only redoes what
is missing.

**Setup.** Copy the launcher template and fill in your cluster:

```bash
cp configs/slurm.example.yaml configs/slurm.yaml   # git-ignored: your cluster details stay local
```

`configs/slurm.yaml` holds:

- the Python interpreter on the cluster (an environment with ProtoQPM's
  dependencies; the jobs check them first);
- the snapshot and log folders;
- `set`, config overrides for this cluster, such as the output, cache, weights
  and dataset paths. They apply after the config file and before `--set` on
  the command line;
- `gpu` and `cpu` resources: partition, gres, memory, CPUs, time, extra
  `sbatch` options (e.g. `mail-user`) and setup lines (e.g. `module load …`, or
  whatever makes your Gurobi license available). Without a `cpu` section the
  whole pipeline runs in one GPU job per seed;
- `stages`, optional per-stage resource overrides (e.g. a longer time limit for
  `finetune`).

**Run.** From the repository on the cluster's login node:

```bash
protoqpm submit configs/cub_uncropped.yaml --dry-run   # print the job scripts
protoqpm submit configs/cub_uncropped.yaml             # submit
protoqpm submit configs/cub.yaml --set experiment.seeds=[2847391]   # one seed only
```

## What a run produces

```
runs/<name>/
  config.yaml                                 resolved configuration of this run
  Trained_DenseModel.pth                      stage 1: dense model
  Results_DenseModel.json                     its test accuracy
  training_logs_dense.csv                     per-epoch losses / accuracies
  ft/
    qpm_constants_saved/A.pt, R.pt            stage 2: QPM constants (prototype-class, prototype-prototype)
    qpm_constants_saved/sel.pt, weight.pt     selected prototypes and binary class assignment
    qpm_constants_saved/qpm_stats.pt          score mean / std of the frozen standardisation
    qpm_sol.json, gurobi.log                  solver statistics and full Gurobi log
    qpm_200_6_FinetunedModel.pth              stage 3: fine-tuned model
    Results_qpm_200_6_FinetunedModel.json
    training_logs_finetune.csv
    projection/
      models/qpm_200_6_FinetunedModel_knn.pth stage 4: final model, the one to use
      Results_qpm_200_6_FinetunedModel_knn.json
      prototype_info.json                     per prototype: source image, patch row/col, similarity, selected?
  metrics.json                                stage 5: interpretability metrics of the finetuned and projected model
  results.json                                summary: accuracy after each stage, QP statistics, timings, metrics
```

Every `*.pth` model is self-contained: it holds the config, class names and
weights, including the selection and assignment, so you can load it with
`load_checkpoint` without the run directory.

## Pretrained models

The ProtoQPM models of the paper are on the Hugging Face Hub,
[zimmerro/ProtoQPM](https://huggingface.co/zimmerro/ProtoQPM): the main results
(DINOv2-B/14, five datasets, two prototype budgets), the other backbones of the
backbone comparison, and the models trained on uncropped CUB images. Each is
addressed by `<backbone>/<dataset>/<budget>/seed_<seed>`:

| | |
|---|---|
| `<backbone>` | `dinov2_base_reg`, `dinov2_small_reg`, `dinov2_large_reg`, `dinov3_base`, `siglip2_base`, `ijepa_h14_in1k` |
| `<dataset>` | `cub`, `cub_uncropped`, `cars`, `dogs`, `aircraft`, and for `dinov2_base_reg` also `imagenet` |
| `<budget>` | `200_6` (200 prototypes, 6 per class), and for `dinov2_base_reg` also `100_5` (not for `cub_uncropped`) |
| `<seed>` | `2847391`, `6190452`, `3748291`, and except on ImageNet-1k `9182736`, `5647382` |

The name alone is the final model, with every prototype projected onto a
training patch. Appending `/finetune` gives the fine-tuned model before
projection (the paper's "unprojected" ProtoQPM).

Such a name works wherever a checkpoint is expected and is downloaded on first
use (needs `pip install -e '.[hub]'`):

```bash
protoqpm evaluate dinov2_base_reg/cub/200_6/seed_2847391 --set data.root=/data/CUB_200_2011
protoqpm predict dinov2_base_reg/cub/200_6/seed_2847391 bird.jpg
```

```python
model, ckpt = protoqpm.load_pretrained("dinov2_base_reg/cub/200_6/seed_2847391")
predictor = protoqpm.Predictor("dinov3_base/cars/200_6/seed_2847391/finetune")
```

The files are `.safetensors`: the weights of the ProtoQPM head, with the
configuration, the class names and each prototype's training image and patch in
the metadata. The model card on the Hub lists the accuracy of every model. The
paper's `cub` models saw images cropped to the bounding boxes beforehand; with
the cropping of this repository their accuracy differs by a few tenths of a
point, as the model card details.

`protoqpm convert` writes the same format when the output name ends in
`.safetensors`.

## Baselines: DINO-QPM and linear probe

Two baselines of the paper are trained with the same code and on the same cached
backbone tokens. Both have no prototypes (`model.use_prototypes: false`): the
channels of the adapter output take the place of the prototypes.

- **DINO-QPM** (`configs/dino_qpm_cub.yaml`): a four-layer adapter with ReLU; the
  feature vector is the mean of the adapted patch tokens. The QP selects 50 of
  the 512 features and assigns 5 to every class. Training uses the feature
  diversity loss in the dense stage and adds the two L1 losses during
  fine-tuning (`fdl_weight`, `l1_fm_weight`, `l1_fv_weight`). The stages are
  dense, qpm and finetune; there is no projection, so the fine-tuned model is
  the final one.
- **Linear probe** (`configs/linear_probe_cub.yaml`): one linear layer on the
  backbone's global token, without adapter and without dropout. With
  `qpm.use_qpm: false` the dense stage is the whole run and
  `Trained_DenseModel.pth` is the final model.

```bash
protoqpm train configs/dino_qpm_cub.yaml --set data.root=/data/CUB_200_2011
protoqpm train configs/linear_probe_cub.yaml --set data.root=/data/CUB_200_2011

protoqpm evaluate runs/dino_qpm_cub/ft/qpm_50_5_FinetunedModel.pth
protoqpm evaluate runs/linear_probe_cub/Trained_DenseModel.pth
```

For another dataset or backbone, change `data` and `backbone` as for ProtoQPM.
On ImageNet-1k the paper's DINO-QPM runs fine-tune for 15 epochs instead of 25.
The `metrics` stage reports the same metrics for both baselines, with features
in place of prototypes: the selected adapter channels for DINO-QPM, and all
backbone dimensions with the dense decision layer for the linear probe (whose
metrics are stored under `dense`). See
[Interpretability metrics](#interpretability-metrics).

The models of the paper's comparison are in the same Hugging Face repository,
under `baselines/`:

| | |
|---|---|
| `baselines/dino_qpm/<backbone>/<dataset>/50_5/seed_<seed>` | the fine-tuned DINO-QPM model (the dense models before the selection are not on the Hub; a local one converts with `protoqpm convert`) |
| `baselines/linear_probe/<backbone>/<dataset>/seed_<seed>` | the linear probe |

with `dinov2_base_reg` as `<backbone>` and the datasets and seeds of the table
above. They load like every other released model:

```python
model, ckpt = protoqpm.load_pretrained("baselines/dino_qpm/dinov2_base_reg/cub/50_5/seed_2847391")
out = model(tokens)      # out.scores: the 512 features, out.maps: their maps over the patches
model.selection          # the 50 features the decision layer uses
```

```bash
protoqpm evaluate baselines/linear_probe/dinov2_base_reg/cub/seed_2847391 --set data.root=/data/CUB_200_2011
```

`protoqpm convert` also accepts DINO-QPM and linear-probe runs in the legacy format.

## Baselines: ProtoPNet, ProtoPool, ComFe and ProtoNonParam

The four prototype baselines of the paper run on the same DINOv2 backbone
through the folder `competitors/`. It holds our adapters, training wrappers
and configs; the methods' own code is not part of this repository and is
fetched at the commits we used:

```bash
python -m competitors.fetch_upstream
python -m competitors.evaluate protopnet baselines/protopnet/dinov2_base_reg/cub/seed_2847391 \
    --config competitors/protopnet/configs/cub_dinov2_basereg.yaml --test-dir /data/cub200_cropped/test_cropped
```

The checkpoints of our runs (CUB-200-2011 and Stanford Cars, five seeds each)
are released next to the ProtoQPM models under `baselines/<method>/`.
[docs/competitors.md](docs/competitors.md) describes the setup, training,
evaluation, the settings of every method and the licences of the fetched code.

## Practical notes

- **Gurobi.** See [Installation](#2-gurobi-license). Without a full license
  the `qpm` stage fails with a "Model too large for size-limited license" error.
- **Compute.** Feature extraction and the two training stages want a GPU. The
  feature cache grows with the backbone: about 2.4 GB for the CUB training split
  with a ViT-B/14, roughly 3.3× that for ViT-g, and 4× for patch-8 models
  (784 patches). The
  QP solve is CPU-only and can take a while for sparse budgets, so tune
  `finetune.time_limit` / `finetune.mip_gap` if needed. Because stages are resumable, you
  can run the `qpm` stage on a different machine.
- **Reproducibility.** Seeds are fixed. Bitwise reproducibility on GPU
  additionally needs `experiment.deterministic: true`. Gurobi results may vary
  across Gurobi versions and thread counts.
- **Tests.** `pytest` runs fast unit tests and a full tiny pipeline on synthetic
  features. The latter is skipped when no Gurobi license is available.
- **Simulability of DINO-QPM.** DINO-QPM features pass a ReLU, so most of
  their patch values are exactly zero. Simulability selects patches by sorting
  these values, and the order of the training images decides between tied
  patches, so the value depends on that order (by a few points on Stanford
  Cars). The papers DINO-QPM values use the order of the datasets annotation
  files; this code reads the images sorted by class folder. ProtoQPM models
  and the linear probe have no such ties and are not affected.

## Citation

If you use ProtoQPM in your research, please cite:

```bibtex
@inproceedings{zimmermann2027protoqpm,
  title     = {{ProtoQPM}: General, Backbone-Aligned Prototypes for Globally Interpretable Image Classification},
  author    = {Zimmermann, Robert and Norrenbrock, Thomas and Rosenhahn, Bodo},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  eprint    = {2612.18322},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2612.18322}
}
```

## License

ProtoQPM is released under the [MIT License](LICENSE). The backbone code under
`src/protoqpm/upstream/` (DINO, DINOv2, DINOv3, I-JEPA) keeps the licenses of
its original authors; each folder contains the respective license file.
