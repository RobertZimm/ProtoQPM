"""Command line interface: ``protoqpm <command> ...``."""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

from .config import DEFAULT_YAML, load_config


def _add_config_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("config", help="YAML config file (see `protoqpm init-config`)")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="SECTION.KEY=VALUE",
                   help="override a config value, e.g. --set finetune.epochs=5 (repeatable)")


def cmd_init_config(args) -> None:
    out = Path(args.path)
    if out.exists() and not args.overwrite:
        sys.exit(f"{out} already exists (use --overwrite).")
    shutil.copyfile(DEFAULT_YAML, out)
    print(f"Wrote {out}. Set at least data.root, then run: protoqpm train {out}")


def cmd_train(args) -> None:
    from .train import STAGES, run
    cfg = load_config(args.config, args.overrides)
    stages = tuple(args.stages.split(",")) if args.stages else STAGES
    results = run(cfg, stages=stages, force=args.force)
    print(json.dumps(results, indent=2))


def cmd_extract(args) -> None:
    from .data import token_datasets
    from .train import resolve_device
    cfg = load_config(args.config, args.overrides)
    train, test = token_datasets(cfg, resolve_device(cfg.experiment.device))
    print(f"train: {len(train)} images -> {train.folder}\ntest:  {len(test)} images -> {test.folder}")


def cmd_evaluate(args) -> None:
    from .config import from_dict
    from .data import TokenDataset, build_cache
    from .train import evaluate, load_checkpoint, resolve_device
    model, ckpt = load_checkpoint(args.checkpoint)
    cfg = from_dict(ckpt["config"])
    for text in args.overrides:
        from .config import parse_override
        section, key, value = parse_override(text)
        cfg = from_dict({section: {key: value}}, cfg)
    device = resolve_device(cfg.experiment.device)
    test = TokenDataset(build_cache(cfg, False, device))
    acc = evaluate(model.to(device), test, cfg, device)
    print(json.dumps({"checkpoint": str(args.checkpoint), "test_images": len(test), "test_acc": acc}, indent=2))


def cmd_backbones(args) -> None:
    from .backbone import describe_weights, list_backbones
    weights_dir = args.weights_dir
    if args.config:
        weights_dir = load_config(args.config, args.overrides).backbone.weights_dir
    print(f"{'arch':<9} {'model_type':<15} {'dim':>5} {'patch':>5} {'cls':>4}  weights")
    for s in list_backbones():
        patch = str(s.patch_size) if s.patch_size else "var"
        print(f"{s.arch:<9} {s.model_type:<15} {s.embed_dim:>5} {patch:>5} {'yes' if s.has_cls_token else 'mean':>4}"
              f"  {describe_weights(s, weights_dir)}")


def cmd_download(args) -> None:
    from .backbone import get_spec, weights_file
    cfg = load_config(args.config, args.overrides)
    b = cfg.backbone
    spec = get_spec(b.arch, b.model_type)
    if spec.arch == "siglip2":
        from .backbone import load_backbone
        load_backbone(b, cfg.data.img_size)
        print(f"siglip2/{spec.model_type}: cached under {b.weights_dir}/siglip2")
        return
    paths = [weights_file(spec, b.weights_dir, b.weights)]
    if spec.base:  # neco / sinder start from DINOv2, dinotxt from the DINOv3 ViT-L
        base = get_spec("dinov3" if spec.arch == "dinov3" else "dinov2", spec.base)
        paths.append(weights_file(base, b.weights_dir))
    for path in paths:
        print(f"{spec.arch}/{spec.model_type}: {path}")


def cmd_submit(args) -> None:
    from .submit import submit
    submit(args.config, args.launcher, overrides=args.overrides, dry_run=args.dry_run)


def cmd_convert(args) -> None:
    from .converter import convert
    out = convert(args.legacy_model, args.output, overrides=args.overrides,
                  legacy_config=args.legacy_config)
    print(f"Wrote {out}. Use it like any ProtoQPM checkpoint, e.g.: protoqpm evaluate {out}")


def cmd_predict(args) -> None:
    from .predict import Predictor
    predictor = Predictor(args.checkpoint, device=args.device)
    for image in args.images:
        pred = predictor(image, top_k=args.top_k)
        print(f"\n{image}\n  prediction: {pred.class_name} ({pred.probabilities[pred.label]:.1%})")
        for name, p in pred.top[1:]:
            print(f"              {name} ({p:.1%})")
        if pred.evidence:
            print("  evidence (prototypes of the predicted class):")
            for e in pred.evidence:
                src = f"  <- {Path(e.source['image']).name} patch ({e.source['patch_row']},{e.source['patch_col']})" \
                    if e.source else ""
                print(f"    prototype {e.prototype:4d}  score {e.score:+.2f}  activation {e.activation:.3f}{src}")


def main(argv: list[str] | None = None) -> None:
    import torch.multiprocessing as mp
    # several jobs on one node exhaust /dev/shm with the default file-descriptor strategy
    mp.set_sharing_strategy("file_system")
    parser = argparse.ArgumentParser(prog="protoqpm", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("init-config", help="write a config file with every option and its default")
    p.add_argument("path", nargs="?", default="protoqpm.yaml")
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_init_config)

    p = sub.add_parser("train", help="run (or resume) dense -> qpm -> finetune -> projection "
                                     "(baselines: the stages their config uses)")
    _add_config_args(p)
    p.add_argument("--stages", help="comma separated subset, e.g. 'dense,qpm' (default: all)")
    p.add_argument("--force", action="store_true", help="rerun stages even if their outputs exist")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("extract", help="only extract and cache the frozen backbone features")
    _add_config_args(p)
    p.set_defaults(func=cmd_extract)

    p = sub.add_parser("backbones", help="list the available backbones and where their weights go")
    p.add_argument("config", nargs="?", help="optional config, to use its backbone.weights_dir")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="SECTION.KEY=VALUE")
    p.add_argument("--weights-dir", default="~/.cache/protoqpm/weights")
    p.set_defaults(func=cmd_backbones)

    p = sub.add_parser("download", help="fetch the backbone weights of a config (no dataset needed)")
    _add_config_args(p)
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("evaluate", help="test accuracy of a checkpoint")
    p.add_argument("checkpoint", help=".pth / .safetensors file, or a released model name (dinov2_base_reg/cub/200_6/seed_2847391)")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="SECTION.KEY=VALUE",
                   help="e.g. --set data.root=/new/path if the dataset moved")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("submit", help="submit a multi-seed run (experiment.seeds) to SLURM, one job per stage")
    _add_config_args(p)
    p.add_argument("--launcher", default="configs/slurm.yaml",
                   help="launcher YAML (default: configs/slurm.yaml, see configs/slurm.example.yaml)")
    p.add_argument("--dry-run", action="store_true", help="print the job scripts without writing or submitting")
    p.set_defaults(func=cmd_submit)

    p = sub.add_parser("convert", help="convert a checkpoint in the legacy format (bare state dict + config.yaml)")
    p.add_argument("legacy_model", help="legacy .pth (Trained_DenseModel.pth, *_FinetunedModel.pth, "
                                          "*_knn.pth) or a run folder")
    p.add_argument("output", help="ProtoQPM checkpoint to write, e.g. cub_dinov2.pth (or .safetensors)")
    p.add_argument("--legacy-config", help="the run's config.yaml (default: searched above the model)")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="SECTION.KEY=VALUE",
                   help="e.g. --set data.root=/data/CUB_200_2011 (real class names, needed for evaluate)")
    p.set_defaults(func=cmd_convert)

    p = sub.add_parser("predict", help="classify images and show the prototype evidence")
    p.add_argument("checkpoint", help=".pth / .safetensors file, or a released model name (dinov2_base_reg/cub/200_6/seed_2847391)")
    p.add_argument("images", nargs="+")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--device", default="auto")
    p.set_defaults(func=cmd_predict)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    args.func(args)


if __name__ == "__main__":
    main()
