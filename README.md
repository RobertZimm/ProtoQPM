# ProtoQPM

**Interpretable image classification with a handful of prototypes per class, on top of a frozen vision foundation model (DINOv2 by default).**

ProtoQPM learns a set of *prototypes* (prototypical image patches) on top of
frozen backbone features, then uses a Quadratic Programming Model (QPM) to pick a
small subset of them and assign **exactly `n_per_class` prototypes to every
class**. A prediction is a sum of evidence: *"this is a Cardinal because these
6 parts look like these 6 training patches"*.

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

This repository is a small, self-contained package that reproduces the
default ProtoQPM training pipeline from the research code. It has one code path
and one preprocessing pipeline, and it runs on every backbone the research code
supports (DINOv2, DINOv3, DINO, iJEPA, SigLIP2, NeCo, SINDER, ResNet-50).
Everything you'd change is set in a YAML file.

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
- [Models trained with the research code](#models-trained-with-the-research-code)
- [What a run produces](#what-a-run-produces)
- [Practical notes](#practical-notes)
- [Relation to the research code](#relation-to-the-research-code)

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

Each block in the figure is set in the config. Keys and option names follow
the research code; the defaults are what the figure shows:

| Block | Config keys | Options |
| --- | --- | --- |
| Backbone (frozen) | `backbone.arch`, `backbone.model_type`, `data.img_size`, `data.normalization` | see [Backbones](#backbones-and-their-weights); `imagenet` \| `backbone` |
| MLP adapter | `model.n_layers`, `hidden_size`, `n_features`, `use_batch_norm`, `activation` | `n_layers: 0` = no adapter; activation `relu` \| `gelu` \| `leaky_relu` \| `tanh` \| `sigmoid` |
| Prototype similarity | `model.n_prototypes`, `proto_init_strat`, `proto_similarity_method`, `proto_rbf_gamma`, `apply_relu` | init `standard` \| `normal`; similarity `cosine` \| `log_l2` (ProtoPNet) \| `rbf` |
| Above-mean masking | `model.feature_maps_focus` | `above_mean_mask` (x · 1[x > mean]) \| `center_relu` (max(x − mean, 0)) \| `none` |
| Max-pool | `model.pooling_type`, `init_method` | `max` \| `avg` \| `smooth_max` (learnable Boltzmann soft max; `init_method` sets its start) |
| BLDD layer (classifier) | `dense.dropout`; `finetune.n_features`, `n_per_class`, `use_normalisation`, `mip_gap`, `time_limit`, `gurobi_threads` | – |

The prototype projection (stage 4) and the RPL loss use the same
`proto_similarity_method` as the forward pass. The RPL temperature is tuned
for cosine similarity, so retune `finetune.rpl_temperature` for `log_l2` or `rbf`.

Training runs in four stages. Each one saves its result, so an interrupted run
resumes where it stopped:

| Stage | What happens | Trains | Output |
| --- | --- | --- | --- |
| 1. `dense` | Prototype model with a dense linear classifier, cross-entropy. | adapter, prototypes, classifier | `Trained_DenseModel.pth` |
| 2. `qpm` | Scores all prototypes on the training set, builds the prototype–class correlation matrix **A** and the prototype similarity matrix **R**, and solves the QPM with Gurobi: choose `n_features` prototypes and assign `n_per_class` to every class. Two classes may not share the same prototype set, and similar prototypes are discouraged from being selected together. | – | `ft/qpm_constants_saved/{sel,weight,qpm_stats,A,R}.pt` |
| 3. `finetune` | The classifier is now fixed: binary weights over (standardised) prototype scores. The adapter and prototypes are finetuned with cross-entropy, **CoFS** (Conservation of Feature Similarity: keep the patch-to-patch similarity structure of the backbone) and **RPL** (Representative Prototype Loss: pull the least represented prototypes towards real patches). | adapter, prototypes | `ft/qpm_<n_features>_<n_per_class>_FinetunedModel.pth` |
| 4. `projection` | Every prototype is replaced by its most similar training patch, so each prototype *is* an actual image region. | – | `ft/projection/models/qpm_…_FinetunedModel_knn.pth`, `ft/projection/prototype_info.json` |

<p align="center">
  <img src="docs/figures/cofs_selfsim.png" alt="Nearest patches in backbone and adapter space for ProtoQPM and DINO-QPM" width="100%">
</p>

<sub><b>Why CoFS (stage 3).</b> Two units per model, each shown with its four
nearest patches in the frozen backbone space 𝒵 (top) and in the adapter space
ℱ (bottom). ProtoQPM's rows agree: its prototypes retrieve the same patches in
both spaces, so the adapter keeps the backbone's self-similarity. DINO-QPM's
abstract features have no real patch behind them (only the most-activating
patch is shown), and its two rows disagree. `finetune.cofs_weight` sets the
strength of this constraint.</sub>

All optimisation uses schedule-free AdamW. Images are resized to `img_size` (224) and
normalised with ImageNet statistics, for every backbone, as in the research code
(see `data.normalization`).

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
DINOv2/DINOv3/DINO/iJEPA/NeCo/SINDER/ResNet backbones.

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

The backbone is chosen with `backbone.arch` and `backbone.model_type`, using the
same names as the research code's `configs/backbones/backbones.yaml`:

```yaml
backbone:
  arch: "dinov2"          # default
  model_type: "base_reg"  # ViT-B/14 with 4 registers
```

| `arch` | `model_type` | dim | patch | global token | weights |
| --- | --- | --- | --- | --- | --- |
| `dinov2` | `small`, `small_reg`, `base`, `base_reg`, `large`, `large_reg`, `giant`, `giant_reg` | 384–1536 | 14 | CLS | automatic ([DINOv2](https://github.com/facebookresearch/dinov2)) |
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

**Where weights go.** Every checkpoint is read from
`<backbone.weights_dir>/<arch>/<file>` (default `~/.cache/protoqpm/weights`).
Public checkpoints are downloaded there on first use (`protoqpm download cfg.yaml`
does it ahead of time, e.g. on a login node with internet). To reuse the
research code's weights folder, point `weights_dir` at it: the file names are
the same, except `dino/small` (official name `dino_deitsmall16_pretrain.pth`)
and the NeCo checkpoints (stored as `neco_<model_type>_*.ckpt`). Alternatively,
`backbone.weights` takes one explicit file path or URL.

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

- CLS-less encoders (iJEPA, SigLIP2) use the mean of the patch tokens as the
  global token, as in the research code. ProtoQPM only uses patch tokens for the
  prototypes. The global token only passes through the adapter's BatchNorm.
- `ijepa/h16_in1k` was trained at 448 px. At other sizes its fixed sin-cos
  positional embedding is rebuilt for the new grid. Set `data.img_size: 448`
  to use it at its native resolution.
- `data.normalization: "backbone"` switches to each backbone's own input
  statistics. Only SigLIP2 differs (mean = std = 0.5). The default `"imagenet"`
  matches the research code.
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
the paper setting) every image is cropped to its ground-truth bounding box.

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
protoqpm train cub.yaml --set experiment.seed=2 --set experiment.name=cub_seed2 --set finetune.n_per_class=5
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
| | `seed` | `42` | Seeds Python, NumPy and PyTorch |
| | `device` | `"auto"` | `auto`, `cpu`, `cuda`, `cuda:1`, … |
| | `deterministic` | `false` | Strict cuDNN determinism (slower) |
| `data` | `dataset` | `"cub"` | `cub` or `imagefolder` |
| | `root` | `""` | Dataset location (see above) |
| | `crop_to_bbox` | `true` | CUB only: crop to ground-truth boxes |
| | `train_dir` / `test_dir` | `"train"` / `"test"` | ImageFolder only |
| | `img_size` | `224` | Square input size |
| | `normalization` | `"imagenet"` | `imagenet` or `backbone` (the backbone's own statistics) |
| | `cache_dir` | `~/.cache/protoqpm/features` | Where backbone tokens are cached |
| | `num_workers` | `4` | DataLoader workers |
| | `extract_batch_size` | `64` | Batch size of the one-time feature extraction |
| `backbone` | `arch` | `"dinov2"` | Backbone family (see [Backbones](#backbones-and-their-weights)) |
| | `model_type` | `"base_reg"` | Variant within the family |
| | `weights_dir` | `~/.cache/protoqpm/weights` | Weights are read from / downloaded to `<weights_dir>/<arch>/<file>` |
| | `weights` | `""` | Optional explicit checkpoint path or URL |
| `model` | `n_layers` | `2` | Adapter depth (0 = no adapter) |
| | `hidden_size` | `2048` | Adapter width |
| | `n_features` | `512` | Adapter output = prototype dimension |
| | `use_batch_norm` | `true` | BatchNorm after every adapter Linear |
| | `activation` | `"gelu"` | `relu`, `gelu`, `leaky_relu`, `tanh`, `sigmoid` |
| | `n_prototypes` | `512` | Prototypes learned in the dense stage |
| | `proto_init_strat` | `"standard"` | `standard` (Kaiming uniform) or `normal` |
| | `proto_similarity_method` | `"cosine"` | `cosine`, `log_l2`, `rbf` |
| | `proto_rbf_gamma` | `1e-3` | `rbf` only |
| | `apply_relu` | `true` | ReLU on the similarity maps |
| | `feature_maps_focus` | `"above_mean_mask"` | `above_mean_mask`, `center_relu`, `none` (`null`) |
| | `pooling_type` | `"max"` | `max`, `avg`, `smooth_max` |
| | `init_method` | `"max"` | `smooth_max` start: `max`, `avg`, `close_to_avg`, `soft_max`, `very_soft` |
| `dense` | `epochs`, `batch_size` | `15`, `32` | |
| | `start_lr`, `weight_decay` | `1e-3`, `7e-4` | |
| | `dropout` | `0.2` | Dropout before the dense classifier |
| `finetune` | `n_features` | `200` | Prototypes kept by the QPM |
| | `n_per_class` | `6` | Prototypes per class |
| | `mip_gap`, `time_limit` | `0.005`, `10800` s | Gurobi tolerances (per solve) |
| | `gurobi_threads` | `0` | Gurobi threads (0 = automatic) |
| | `use_normalisation` | `true` | Standardise prototype scores in the sparse head |
| | `epochs`, `batch_size` | `15`, `16` | |
| | `start_lr`, `weight_decay` | `5e-3`, `8e-4` | |
| | `cofs_weight` | `1.0` | Weight of CoFS (0 disables) |
| | `rpl_weight` | `1.0` | Weight of RPL (0 disables) |
| | `rpl_temperature` | `0.3` | Softness of RPL's max over patches |
| | `rpl_worst_k_fraction` | `0.1` | RPL averages over this fraction of least represented prototypes |
| `projection` | `use_projection` | `true` | Project prototypes onto training patches |
| | `batch_size` | `64` | |
| `eval` | `batch_size` | `64` | |
| | `every_n_epochs` | `5` | Test accuracy cadence during training (last epoch always) |

Keys with a fixed set of values are checked when the config is loaded.
The defaults are the ProtoQPM settings from the research code.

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
protoqpm convert RESEARCH_MODEL OUT.pth        convert a vfm_xai model (see below)
         [--set data.root=...] [--research-config config.yaml]
protoqpm predict CHECKPOINT IMG [IMG ...]      prediction + prototype evidence
                 [--top-k 5] [--device auto]
```

Add `-v` before the command for debug logging (`protoqpm -v train ...`).

Typical workflows:

```bash
# try a different sparsity on an existing dense model: reuse Trained_DenseModel.pth from another run
mkdir -p runs/cub_n5 && cp runs/cub/Trained_DenseModel.pth runs/cub_n5/
protoqpm train cub.yaml --set experiment.name=cub_n5 --set finetune.n_per_class=5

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
    e.prototype, e.score, e.activation                   # index, standardised score, cosine activation
    e.heatmap                                            # activation map over the patch grid (16x16 for ViT-B/14)
    e.source                                             # training image + patch it was projected to

# the bare head, on token tensors you computed yourself
model, ckpt = protoqpm.load_checkpoint(final)
out = model(tokens)            # tokens: (B, N + 1, D), e.g. (B, 257, 768) = 256 patch tokens + CLS for DINOv2 ViT-B/14
out.logits, out.scores, out.maps, out.embeddings
```

## Models trained with the research code

`protoqpm convert` turns a model trained with the research code (`vfm_xai`)
into a ProtoQPM checkpoint, so you can reuse existing runs without training
again:

```bash
# a single model file ...
protoqpm convert <log_dir>/ft/projection/models/qpm_200_6_FinetunedModel_knn.pth cub_dinov2.pth \
    --set data.root=/data/CUB_200_2011
# ... or a run folder (then the most advanced model in it is used: *_knn.pth > *_FinetunedModel.pth > Trained_DenseModel.pth)
protoqpm convert <log_dir> cub_dinov2.pth --set data.root=/data/CUB_200_2011

protoqpm evaluate cub_dinov2.pth
protoqpm predict  cub_dinov2.pth bird.jpg
```

What it reads, the same way the research loader does:

- the model `.pth`, a bare state dict, mapped as `seq.*` → adapter,
  `proto_layer.prototypes` → prototypes, and `sldd_layer.*` → classifier;
- the run's `config.yaml`, searched in the folders above the model. It sets the
  backbone (`arch`, `model_type`), `data.img_size` and every `model`, `dense` and
  `finetune` setting, and is translated to the ProtoQPM config;
- for finetuned models, `qpm_constants_saved/sel.pt` (selected prototypes) and
  the `(classes × selected)` assignment and score mean/std stored in the model
  itself (`sldd_layer.layer.weight`, `sldd_layer.mean`, `sldd_layer.std`).

`--set` overrides any setting of the converted config. Set `data.root` to get
the real class names, which the research checkpoints don't store, and to be
able to run `evaluate`. Without it, classes are named `class_000`, ….

Only ProtoQPM models can be converted: the linear MLP adapter, a single
embedding per prototype and the QPM (or dense) classifier. Other research
settings (`relu_shift`, `proto_pre_pooling_mode`, `scale_feat_vec`, a
transformer adapter, Q-SENN/SLDD heads, …) are refused with the offending key.

The converter was checked against real `vfm_xai` models for the default
ProtoQPM settings and for the `n_layers`, `use_dropout`, `use_batch_norm`,
`activation`, `proto_similarity_method`, `feature_maps_focus`, `pooling_type`
and `use_normalisation` options. Dense, finetuned and projected models give the
same logits up to float rounding (≤ 1e-6).

The research `prototype_info.json` is kept in the checkpoint as
`research_prototype_info`, but `predict` doesn't show where converted
prototypes came from.

## What a run produces

```
runs/<name>/                                  (file names as in the research code)
  config.yaml                                 resolved configuration of this run
  Trained_DenseModel.pth                      stage 1: dense model
  Results_DenseModel.json                     its test accuracy
  training_logs_dense.csv                     per-epoch losses / accuracies
  ft/
    qpm_constants_saved/A.pt, R.pt            stage 2: QPM constants (prototype-class, prototype-prototype)
    qpm_constants_saved/sel.pt, weight.pt     selected prototypes and binary class assignment
    qpm_constants_saved/qpm_stats.pt          score mean / std used by the sparse head
    qpm_sol.json, gurobi.log                  solver statistics and full Gurobi log
    qpm_200_6_FinetunedModel.pth              stage 3: finetuned QPM model
    Results_qpm_200_6_FinetunedModel.json
    training_logs_finetune.csv
    projection/
      models/qpm_200_6_FinetunedModel_knn.pth stage 4: final model, the one to use
      Results_qpm_200_6_FinetunedModel_knn.json
      prototype_info.json                     per prototype: source image, patch row/col, similarity, selected?
  results.json                                summary: accuracy after each stage, QP statistics, timings
```

Every `*.pth` model is self-contained: it holds the config, class names and
weights, including the selection and assignment. The research code stores bare
state dicts instead. You can load it with
`load_checkpoint` without the run directory.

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

## Relation to the research code

This package was distilled from the ProtoQPM research codebase (`vfm_xai`,
roughly 145k lines) down to about 2k lines of its own code, plus the vendored
backbone model code. It keeps the default ProtoQPM configuration and every
backbone, and drops everything else:

- **Kept:** every trainable backbone of the research code (DINOv2, DINOv3 ViT /
  ConvNeXt / DINOTxt, DINO, iJEPA, SigLIP2, NeCo, SINDER, ResNet-50) with the
  same `(arch, model_type)` names and the same final-layer tokens (CLS, or the
  patch mean for CLS-less encoders), ImageNet normalisation, the linear MLP
  adapter (`n_layers`, `use_batch_norm`, `activation`), the prototype layer with
  its similarity (`cosine`, `log_l2`, `rbf`), focus (`above_mean_mask`,
  `center_relu`) and pooling (`max`, `avg`, `smooth_max`) options, the
  dense → QPM (iterative mode with class-sparsity and deduplication refinement
  and the clique-based similarity penalty) → finetune (CE + CoFS + RPL) → kNN
  projection pipeline, schedule-free AdamW, and the research code's config key
  names and run-directory file names.
- **Removed:** the reference-only DreamSim backbone, multi-layer feature
  access, the text side of the text-aligned backbones (prototype naming), the legacy
  min-max input normalisation, Q-SENN/SLDD regimes, the transformer adapter,
  multi-embedding prototypes, shifted-ReLU warmup, pre-pooling softmax modes,
  other losses (FDL, L1, spatial
  diversity, …), QPM ablation, linearised and hierarchical modes, SLURM/sweep
  orchestration, DDP, LMDB stores and the evaluation-metric suite (only test
  accuracy is reported).

The ported parts were checked numerically against the original implementation:

- identical DINOv2 backbone tokens: max |diff| = 0;
- model outputs in dense and sparse mode within 1e-7;
- identical CoFS, RPL and gradients;
- identical QPM selections and assignments on test problems.

Backbone differences from the research loaders, all deliberate:

- `dinov2/giant[_reg]` is built with the SwiGLU FFN of the official ViT-g/14
  release. The research loader builds it with an MLP FFN, which cannot load
  those weights.
- `dinov2/dinotxt_large` is listed in the research registry but has no loader
  there, so it is not offered here either. `dinov3/dinotxt_large` is supported.
- `resnet50` uses the last-stage feature map as patch tokens. In the research
  code ResNet-50 is trained end to end through a separate CNN path, so results
  are not comparable.
- NeCo checkpoints come from the [official Hugging Face release](https://huggingface.co/FunAILab/NeCo).
  For `base_reg` the `neco_on_dinov2r_vit14_model.ckpt` file is used. Check it
  against your own copy if you need an exact match.

The vendored model code keeps its original licenses: DINO and DINOv2 Apache-2.0,
DINOv3 the DINOv3 License, I-JEPA CC BY-NC 4.0 (see `src/protoqpm/upstream/*/LICENSE*`).

The only intended data difference: CUB crops are cut on the fly from
`bounding_boxes.txt`, whereas the research runs read pre-cropped JPEGs. Use the
`imagefolder` layout on those files if you need the exact same pixels.
