# Prototype baselines (`competitors/`)

The paper compares ProtoQPM with four prototype methods, all on the same
DINOv2 ViT-B/14 (with registers) backbone that ProtoQPM uses: ProtoPNet,
ProtoPool, ComFe and ProtoNonParam. The folder `competitors/` contains what is
needed to train and evaluate them and to load the released checkpoints.

## What is in this repository and what is not

**The code of the four methods is not part of this repository.** It stays in
its authors' repositories and under its authors' terms. `competitors/` holds
only our own glue code: build factories that put each model on the shared
backbone, adapters with one common interface, training wrappers, configs, and
a script that fetches each method at a pinned commit.

| Method | Repository | Pinned commit | Licence |
|---|---|---|---|
| ProtoPNet | https://github.com/cfchen-duke/ProtoPNet | `81bf2b70cb60e4f36e25e8be386eb616b7459321` | MIT |
| ProtoPool | https://github.com/gmum/ProtoPool | `2bd42882282fd309b3b70faa62a73c3c88cddd56` | MIT-style (`license.txt`) |
| ComFe | https://github.com/emannix/comfe-component-features | `2feeb2110fdde6fa22a1718ff64bf36066b8be40` | Apache-2.0 |
| ProtoNonParam | https://github.com/zijizhu/proto-non-param | `c41f3443b3dee7670d5272a261a591a859481f1f` | no licence file |

ProtoNonParam is published without a licence. This repository does not
redistribute any of it; fetching and using it is subject to its authors'
rights. The pins are also stored in `competitors/<name>/UPSTREAM_COMMIT.txt`,
which is what the fetch script reads.

The MIT licence of this repository covers the files in `competitors/` only,
not the fetched code and not the pretrained DINOv2 weights.

## Setup

Install the package as described in the README, then fetch the methods:

```bash
python -m competitors.fetch_upstream            # all four
python -m competitors.fetch_upstream comfe      # or only some
python -m competitors.fetch_upstream --check    # verify the commits of what is there
```

Each method is cloned into `competitors/<name>/upstream/` (git-ignored) and
the hash of the checked-out commit is compared with the pin. Use
`--dest <folder>` together with the environment variable
`PROTOQPM_COMPETITORS_UPSTREAM=<folder>` to keep the checkouts elsewhere.
ProtoPNet and ProtoPool also need the ProtoNonParam checkout, because they use
its block-expanded backbone (see below).

All commands are run from the repository root (`competitors` is a top-level
folder, not an installed package).

Additional Python packages, by method:

| Method | Packages beyond those of `protoqpm` |
|---|---|
| ProtoPNet | `opencv-python`, `matplotlib` |
| ProtoPool | `opencv-python`, `matplotlib`, `tensorboard` |
| ProtoNonParam | `lightning`, `torchmetrics`, `einops`, `albumentations`, `opencv-python`, `pandas`, `scipy` |
| ComFe | `lightning`, `torchmetrics`, `hydra-core`, `hydra-colorlog`, `pyrootutils`, `lightly`, `rich`, `omegaconf`, and the further packages in its `pyproject.toml` |

The runs of the paper used PyTorch 2.4, Lightning 2.6 and albumentations 2.0.
Two small compatibility shims are applied when the fetched code is imported,
without changing the fetched files: ComFe imports `xformers` although the
paper's configuration does not use it, so a placeholder is registered when
that package is missing; and ProtoNonParam imports a helper that
albumentations 2 removed, which is supplied for it (only its unused
part-annotation dataset calls it).

The backbone weights are the public DINOv2 file
`dinov2_vitb14_reg4_pretrain.pth`. `protoqpm.backbone` downloads it to
`~/.cache/protoqpm/weights/` on first use; `--weights-dir` selects another
cache folder.

## Data

All methods read class folders (`<folder>/<class>/<image>`); classes are the
sorted folder names.

**CUB-200-2011**, cropped to the bounding boxes as in ProtoPNet:

```bash
python -m competitors.prepare_cub /data/CUB_200_2011 /data/cub200_cropped --augment
```

This writes `train_cropped/` (5994 images) and `test_cropped/` (5794 images).
With `--augment` it also runs ProtoPNet's offline augmentation script
(`pip install Augmentor`), which writes `train_cropped_augmented/` with 30
augmented copies per training image. ProtoPNet, ProtoNonParam and ComFe train
on the augmented folder; ProtoPool trains on `train_cropped/` with online
augmentation.

**Stanford Cars**: `python scripts/prepare_stanford_cars.py /data/stanford_cars`
writes `train/` and `test/`.

## Training

```bash
python -m competitors.<method>.train --config <training config> --seed <seed> --out <run folder>
```

for example

```bash
python -m competitors.protopnet.train \
    --config competitors/protopnet/configs/training/cub.yaml --seed 2847391 \
    --out runs/protopnet_cub_2847391 \
    --set data.train_dir=/data/cub200_cropped/train_cropped_augmented \
    --set data.test_dir=/data/cub200_cropped/test_cropped \
    --set data.train_push_dir=/data/cub200_cropped/train_cropped
```

`--set section.key=value` changes single config values; the data folders can
also be written into a copy of the config. ComFe takes one folder,
`data.root`, which holds the split folders. The paper's seeds are 2847391,
6190452, 3748291, 9182736 and 5647382. A run folder receives `checkpoint.pth`,
`meta.json` (the arguments needed to rebuild the model) and `train.log`.
Training needs a GPU (the ProtoPNet code requires CUDA); 11 GB of memory are
enough for all four.

The shipped configs (`competitors/<method>/configs/training/{cub,cars}.yaml`)
hold the settings of the paper's runs:

| Method | Backbone | CUB | Stanford Cars |
|---|---|---|---|
| ProtoPNet | 3 inserted blocks trained | 1000 prototypes, 21 epochs, pushes at 10 and 20, offline-augmented crops | 980 prototypes, 50 epochs, pushes at 40 and 45, constant learning rate, random resized crop |
| ProtoPool | 3 inserted blocks trained | pool of 202, 5 slots per class, 140 epochs + 20 last-layer epochs, geometric Gumbel schedule, online augmentation, CUB statistics | pool of 195, 50 + 20 epochs, ProtoPool's square-root Gumbel schedule, random resized crop |
| ProtoNonParam | 1 inserted block trained | 5 prototypes per class, 1 + 5 epochs, offline-augmented crops | 1 + 49 epochs, random resized crop |
| ComFe | frozen | 3 class prototypes per class, 10 epochs, offline-augmented crops plus ComFe's augmentations | 50 epochs, ComFe's augmentations |

Notes on these settings:

- **Backbone adaptation.** ComFe keeps the backbone frozen. ProtoNonParam
  adapts DINOv2 by block expansion: copies of existing transformer blocks,
  initialised as the identity, are inserted and trained while all original
  weights stay frozen. ProtoPNet and ProtoPool use the same adaptation with
  three inserted blocks, as in the comparison of the ProtoNonParam paper. The
  block-expanded ViT is built by the ProtoNonParam code and interpolates the
  positional embedding with that code's settings (antialiased, no offset),
  which differ slightly from those of `protoqpm.backbone`.
- **Checkpoint selection.** No dataset has a validation split here. ProtoPNet
  and ProtoPool keep the pushed model with the best test accuracy, ComFe the
  epoch with the best test accuracy, ProtoNonParam the last epoch. The
  reported baseline accuracies are therefore selected on the test set for
  three of the four methods.
- **ProtoPool.** The CUB runs use a Gumbel schedule that differs from
  ProtoPool's own (`train.gumbel_schedule: geometric`, see
  `competitors/protopool/train.py`); with the original schedule training
  collapsed for some seeds on this backbone. The Cars runs use the original
  schedule. The training loop is written out in our wrapper, following
  ProtoPool's routine, without mixup, TensorBoard logging and the image files
  of the push. Before building the model it draws the random numbers that
  constructing the plain backbone takes, as the paper's runs did, so that a
  seed starts from the initial weights of the paper's run with that seed.
- **ProtoPNet on CUB, end of the run.** After each push the last layer is
  trained alone for 20 passes. The paper's runs stopped 3 to 5 passes after
  the push of epoch 20, so the config ends the run 4 passes after the last
  push (`train.final_last_layer_iterations`; without the key all 20 passes
  run). The run takes about 21 hours on one GPU and rewrites its checkpoint
  whenever a pushed model improves, so an interrupted run keeps its best one.
- **ProtoPNet on CUB, batch size.** The released checkpoints of the seeds
  2847391 and 3748291 were trained with batch size 80, those of the other
  three seeds with the shipped batch size 64. All five are the model pushed at
  epoch 20, where the shipped 21-epoch schedule ends.
- **Normalisation.** All models are evaluated on images normalised with the
  dataset statistics, as in the paper, although ProtoPNet, ProtoNonParam,
  ComFe and ProtoPool on Stanford Cars were trained with the ImageNet
  statistics. The evaluation configs keep this, because it is how the reported
  numbers were measured.
- **ProtoPool on CUB is sensitive to the run.** The five seeds of the paper
  spread from 73.6 to 76.0 %, more than for the other baselines, and the
  evaluation of the same model changes by up to 0.3 points with the GPU type.
  The result also depends strongly on the initial weights. Retraining with
  this code, the shipped config and seed 2847391 reached 74.6 % when the head
  starts from the same random draw as in the paper's run (the wrapper
  reproduces that draw), and 66.6 % from another draw; the research code and
  this wrapper give bitwise identical results from the same start on CPU.
  The numbers are those of
  our runs on DINOv2 ViT-B/14; they are not the numbers of the ProtoPool
  publication, which we did not reproduce on this backbone. Run several seeds
  before relying on a ProtoPool result.
- Reruns reproduce the settings, not the exact numbers: the order of random
  draws, library versions and the GPU affect the result. The ProtoPool
  wrapper starts a seed from the initial weights of the paper's run; this has
  not been established for the other wrappers.

## Evaluation

```bash
python -m competitors.evaluate <method> <checkpoint> \
    --config competitors/<method>/configs/cub_dinov2_basereg.yaml \
    --test-dir /data/cub200_cropped/test_cropped
```

`<checkpoint>` is a released checkpoint folder (see below) or the
`checkpoint.pth` of a training run. The script prints the top-1 test accuracy
and the shapes of the adapter's outputs, and writes both to `--out <file>` as
JSON. The evaluation protocol of the paper is in the configs: 224 px input
normalised with the dataset statistics, a square resize for the cropped CUB
images, and a shorter-side resize with a centre crop for Stanford Cars.
(Some methods were trained with ImageNet statistics; the evaluation uses the
dataset statistics for all models, as ProtoQPM's evaluation does.)

What is covered and what is not:

- Covered: test accuracy, and the adapter interface that the paper's
  interpretability metrics are computed from. Every adapter
  (`competitors/<method>/adapter.py`) offers
  - `adapter(x)[0]`: logits;
  - `adapter.proto_layer.prototypes`: the prototype vectors `(K, D)`, with
    `similarity_method` naming the comparison (`l2` for ProtoPNet and
    ProtoPool, `cosine` for ComFe and ProtoNonParam);
  - `adapter(x, ret_pre_feat_maps=True, with_feature_maps=True, with_final_features=True)`:
    additionally the feature map the prototypes are compared with
    `(B, D, 16, 16)`, the activation map of every prototype `(B, K, 16, 16)`
    and the pooled activations `(B, K)`;
  - `adapter.class_weight_matrix()`: the class-to-prototype weights
    `(classes, K)`; for ProtoPool also `grounding_decision_matrix()`, the
    weights of its last layer.
- The interpretability metrics of the paper are computed from this interface
  by `competitors.metrics`, see the next section.
- Not covered: the visualisation scripts of the four methods (they can be run
  from the fetched code). The option of the research code to project
  prototypes onto training patches after training is not included.

ProtoPool samples its class-to-prototype assignment with Gumbel noise even at
test time. The adapter uses the assignment that sampling converges to, so its
output is deterministic.

## Interpretability metrics

```bash
python -m competitors.metrics <method> <checkpoint> \
    --config competitors/<method>/configs/cub_dinov2_basereg.yaml \
    --train-dir /data/cub200_cropped/train_cropped \
    --test-dir /data/cub200_cropped/test_cropped \
    --cub-root /data/CUB_200_2011 --out result.json
```

This computes the metrics of the paper's interpretability table for a
baseline. The metric code is that of the `protoqpm` metrics stage
(`protoqpm.metrics`, see the README); only the tensors come from the adapter.
`--train-dir` is the training image folder without offline augmentation. Both
splits are read in order, without augmentation, under the evaluation
preprocessing of the config. Values are on a 0–1 scale; the paper prints them
×100, averaged over the five seeds.

| Key | Paper | Computed from |
| --- | --- | --- |
| `class_independence`, `class_independence_min` | CI (mean, minimum) | pooled activations of all units on the train split (`with_final_features`) |
| `structural_grounding` | SG (CUB) | `class_weight_matrix()` |
| `structural_grounding_decision` | SG of ProtoPool | `grounding_decision_matrix()`, the weights of its last layer |
| `linear_cka` | LCKA | patch tokens of the frozen public backbone and the features the prototypes are compared with (`ret_pre_feat_maps`), all train patches |
| `linear_cka_prototype_maps` | – | the same with the prototype activation maps (`with_feature_maps`) in place of the features |
| `simulability` (`_min`, `_max`) | Simul. | cosine of every prototype with those features over all train patches; reference: DINOv3 ViT-B/16 on the same preprocessed images |
| `sid_max@k`, `sid_avg@k` | SD@k, SID@k | prototype activation maps on the test split, with the weights of `class_weight_matrix()` |
| `accuracy` | – | test split |

Structural grounding needs CUB's class attributes: `--cub-root` is the
original `CUB_200_2011` folder (the class folders of the cropped images are in
the same order), or `--class-similarity` a saved class-by-class matrix. Without
either it is skipped. Simulability needs the DINOv3 ViT-B/16 weights (a manual
download, see the README; `--reference-weights <file>`), and
`--no-simulability` skips it. `--limit N` uses N evenly spaced images of each
split, for a quick check.

How the rows of the paper's table are read:

- **Simulability uses the cosine for every method**, also for ProtoPNet and
  ProtoPool, whose own similarity is a function of the L2 distance. The
  activation is not rectified.
- **ProtoPool**: the class-to-prototype assignment (`class_weight_matrix()`,
  slot counts) shares prototypes between classes, the last layer is nearly
  block-diagonal over the slots. The paper's SG is the last-layer reading,
  `structural_grounding_decision`.
- **ComFe**: the paper's Simulability is the one of the deployed units. Run
  with `--set model.comfe_unit_space=deployed`: the units are then the
  channels of the per-patch class-prototype scores ComFe classifies from, and
  a unit's activation is the raw channel value. With the default
  (`backbone`) the prototypes are compared with the frozen backbone tokens.
  The paper reports no LCKA for ComFe, because its features are the frozen
  backbone tokens (`linear_cka` is then 1). Class independence, SG and the
  spatial diversity do not depend on the unit space.
- **LCKA**: the paper's values are `linear_cka`. The research evaluation
  computed the LCKA of the four baselines on training images under its
  training augmentation (flip, colour jitter, TrivialAugment); this script
  uses the images without augmentation, as for ProtoQPM, so its values differ
  slightly from the printed ones.

Memory: Simulability holds the features and the reference tokens of all train
patches in RAM (fp16, about 5 GB for CUB with 768-dimensional features) and a
float32 copy of the features while scoring. Per prototype it sorts all train
patches on the CPU, so a model with about 1000 prototypes takes several
minutes after the forward passes.

## Released checkpoints

A released baseline checkpoint is a folder with two files:

- `model.safetensors`: every tensor of the model except the frozen backbone
  weights, i.e. the head, the prototypes and, for the block-expanded models,
  the inserted backbone blocks;
- `config.json`: method, dataset, seed, number of classes, the pinned commit
  of the method's code, the backbone (with the SHA-256 of the weight file),
  and the arguments needed to rebuild the model.

The frozen DINOv2 weights are not redistributed; the loader takes them from
the public file.

```python
from competitors.export import load_released

adapter = load_released("baselines/protopnet/dinov2_base_reg/cub/seed_2847391")   # needs the fetched ProtoPNet code
logits = adapter(images)[0]                                # images: normalised (B, 3, 224, 224)
```

The checkpoints of the paper's runs are in the Hugging Face repository of the
ProtoQPM models, [zimmerro/ProtoQPM](https://huggingface.co/zimmerro/ProtoQPM),
under `baselines/<method>/dinov2_base_reg/<dataset>/seed_<seed>` with the
methods `protopnet`, `protopool`, `comfe` and `proto_non_param`, the datasets
`cub` and `cars`, and the five seeds. Such a name is accepted wherever a
released checkpoint folder is (`load_released`, `competitors.evaluate`); the
two files are downloaded on first use (`pip install huggingface_hub`). A local
folder with the two files works the same way.

`load_released` rebuilds the model with the method's code, loads the public
backbone weights through `protoqpm.backbone`, and then the released tensors.
It fails if the file and the rebuilt model do not match exactly.

To create such a folder from a training run:

```bash
python -m competitors.export <method> <run>/checkpoint.pth <out folder> \
    --config competitors/<method>/configs/cub_dinov2_basereg.yaml
```

The exporter removes a backbone tensor only after checking that it is
bit-identical to the public weight; otherwise it stops.

Approximate sizes (CUB): ProtoPNet 434 MB to 87 MB, ProtoPool 434 MB to 87 MB,
ProtoNonParam 378 MB to 31 MB, ComFe 571 MB to 139 MB.

## Tests

`tests/test_competitors.py` runs without the fetched code and without
downloads (configs, checkpoint format, fetch script with git replaced by a
fake). The tests that build the real models are skipped, with the fetch
command in the skip message, for every method whose code is absent. The
metrics are tested on a small stand-in adapter (always) and on the real models
with random weights (when the code is fetched).
