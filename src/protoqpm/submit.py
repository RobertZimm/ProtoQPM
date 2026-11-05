"""Submit a multi-seed ProtoQPM run to a SLURM cluster.

``protoqpm submit CONFIG --launcher LAUNCHER.yaml`` freezes the current code
and config into a snapshot folder and submits one SLURM array job per stage,
with one array task per seed in ``experiment.seeds``. Every task writes to
``<output_dir>/<name>/seed_<seed>/``::

    extract   (GPU, 1 job)             fill the feature cache once for all seeds
    dense     (GPU, array)             after extract
    qpm       (CPU, array)             after the dense task of the same seed
    finetune  (GPU, array)             after the qpm task of the same seed; also runs projection
    metrics   (GPU, array)             after the finetune task of the same seed: interpretability metrics

Without a ``cpu`` section in the launcher, dense, qpm, finetune, projection and metrics
run together in one GPU array job. Stages are resumable, so resubmitting a run
only redoes what is missing.

Launcher file (all keys optional except ``gpu.partition``)::

    python: /path/to/env/bin/python       # interpreter on the cluster (default: the current one)
    snapshot_dir: ~/slurm/protoqpm        # frozen code + config + job scripts
    log_dir: ~/slurm/protoqpm/logs        # SLURM stdout / stderr
    set:                                  # config overrides for this cluster
      - data.root=/data/CUB_200_2011
    gpu:
      partition: gpu
      gres: "gpu:1"
      mem_gb: 64
      cpus_per_task: 6
      timeout_min: 180
      additional_parameters: {mail-type: FAIL}
      setup: ["module load cuda"]         # shell lines run before the job
    cpu:                                  # optional: run the QP stage on CPU nodes
      partition: cpu
      mem_gb: 32
      cpus_per_task: 8
    stages:                               # optional per-stage overrides of gpu / cpu resources
      finetune: {timeout_min: 720}        # keys: extract, dense, qpm, finetune (finetune + projection), metrics, train
"""
from __future__ import annotations

import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

from .config import load_config

REQUIRED_MODULES = ("torch", "torchvision", "numpy", "PIL", "tqdm", "schedulefree", "gurobipy", "networkx",
                    "scipy", "yaml")


def load_launcher(path: str | Path) -> dict:
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"No launcher file {path}. Copy configs/slurm.example.yaml to "
                                "configs/slurm.yaml and fill in your cluster.")
    with open(path) as f:
        launcher = yaml.safe_load(f) or {}
    if "partition" not in (launcher.get("gpu") or {}):
        raise ValueError(f"{path}: the launcher needs at least gpu.partition")
    unknown = set(launcher) - {"python", "snapshot_dir", "log_dir", "set", "gpu", "cpu", "stages"}
    if unknown:
        raise KeyError(f"{path}: unknown launcher keys {sorted(unknown)}")
    return launcher


def _sbatch_header(name: str, res: dict, log_dir: str, array: str | None) -> list[str]:
    lines = ["#!/bin/bash", f"#SBATCH --job-name={name}", f"#SBATCH --partition={res['partition']}"]
    if res.get("gres"):
        lines.append(f"#SBATCH --gres={res['gres']}")
    if res.get("mem_gb"):
        lines.append(f"#SBATCH --mem={int(res['mem_gb'])}G")
    if res.get("cpus_per_task"):
        lines.append(f"#SBATCH --cpus-per-task={int(res['cpus_per_task'])}")
    if res.get("timeout_min"):
        lines.append(f"#SBATCH --time={int(res['timeout_min'])}")
    for key, value in (res.get("additional_parameters") or {}).items():
        lines.append(f"#SBATCH --{key}={value}")
    if array:
        lines.append(f"#SBATCH --array={array}")
    pattern = "%x_%A_%a" if array else "%x_%j"
    lines += [f"#SBATCH --output={log_dir}/{pattern}.out", f"#SBATCH --error={log_dir}/{pattern}.err", ""]
    return lines


def _job_script(name: str, res: dict, log_dir: str, array: str | None, body: list[str],
                python: str, snapshot: Path) -> str:
    lines = _sbatch_header(name, res, log_dir, array)
    # cluster setup first: profile scripts are often not `set -e` safe
    lines += [*res.get("setup", []), "", "set -eo pipefail",
              f"export PYTHONPATH={shlex.quote(str(snapshot / 'code'))}${{PYTHONPATH:+:$PYTHONPATH}}",
              f"PY={shlex.quote(python)}",
              f'"$PY" -c "import {", ".join(REQUIRED_MODULES)}" '
              '|| { echo "protoqpm: missing Python packages in $PY (see README, Installation)"; exit 3; }',
              *body, ""]
    return "\n".join(lines)


def build_jobs(config: str | Path, launcher: dict, overrides: list[str], snapshot: Path):
    """Job descriptions (name, script, dependency on an earlier job) for one submission."""
    overrides = [*(launcher.get("set") or []), *overrides]
    cfg = load_config(config, overrides)  # validates the config before anything is submitted
    seeds = cfg.experiment.seeds
    python = launcher.get("python") or sys.executable
    log_dir = str(Path(launcher.get("log_dir") or snapshot / "logs").expanduser())
    cfg_file = snapshot / "config.yaml"
    name = cfg.experiment.name
    seed_lines = [f"SEEDS=({' '.join(str(s) for s in seeds)})", "SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}",
                  f'RUN="{name}/seed_$SEED"', 'echo "protoqpm: seed $SEED -> $RUN"']

    def train(stages: str) -> list[str]:
        return [*seed_lines, f'"$PY" -m protoqpm.cli train {shlex.quote(str(cfg_file))} --stages {stages} '
                             '--set experiment.seed=$SEED --set "experiment.name=$RUN"']

    array = f"0-{len(seeds) - 1}"
    gpu, cpu = launcher["gpu"], launcher.get("cpu")
    per_stage = launcher.get("stages") or {}

    def res(stage: str, base: dict) -> dict:
        extra = per_stage.get(stage) or {}
        merged = {**base, **extra}
        if "additional_parameters" in extra:
            merged["additional_parameters"] = {**(base.get("additional_parameters") or {}),
                                               **extra["additional_parameters"]}
        return merged

    tag = name.replace("/", "_")
    jobs = [{"name": f"pq_{tag}_extract", "after": None,
             "script": _job_script(f"pq_{tag}_extract", res("extract", gpu), log_dir, None,
                                   [f'"$PY" -m protoqpm.cli extract {shlex.quote(str(cfg_file))}'], python, snapshot)}]
    if cpu:
        for stage, base, stages in (("dense", gpu, "dense"), ("qpm", cpu, "qpm"),
                                    ("finetune", gpu, "finetune,projection"), ("metrics", gpu, "metrics")):
            jobs.append({"name": f"pq_{tag}_{stage}", "after": len(jobs) - 1,
                         "corr": stage != "dense",  # per seed: task i waits for task i of the previous stage
                         "script": _job_script(f"pq_{tag}_{stage}", res(stage, base), log_dir, array,
                                               train(stages), python, snapshot)})
    else:
        jobs.append({"name": f"pq_{tag}_train", "after": 0, "corr": False,
                     "script": _job_script(f"pq_{tag}_train", res("train", gpu), log_dir, array,
                                           train("dense,qpm,finetune,projection,metrics"), python, snapshot)})
    return jobs, cfg, overrides


def submit(config: str | Path, launcher_path: str | Path, overrides: list[str] | None = None,
           dry_run: bool = False) -> list[str]:
    """Snapshot code + config and submit the stage jobs; returns the SLURM job ids."""
    launcher = load_launcher(launcher_path)
    root = Path(launcher.get("snapshot_dir") or "~/slurm/protoqpm").expanduser()
    snapshot = root / time.strftime("%Y%m%d_%H%M%S")
    jobs, cfg, _ = build_jobs(config, launcher, overrides or [], snapshot)
    if dry_run:
        print(f"# snapshot: {snapshot} (not written)\n# seeds: {cfg.experiment.seeds}\n")
        for i, job in enumerate(jobs):
            dep = "" if job["after"] is None else \
                f"  (after{'corr' if job.get('corr') else 'ok'} {jobs[job['after']]['name']})"
            print(f"# ---- job {i}: {job['name']}{dep}\n{job['script']}")
        return []

    package = Path(__file__).resolve().parent
    shutil.copytree(package, snapshot / "code" / "protoqpm",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".claude"))
    cfg.save(snapshot / "config.yaml")
    Path(launcher.get("log_dir") or snapshot / "logs").expanduser().mkdir(parents=True, exist_ok=True)
    ids: list[str] = []
    for i, job in enumerate(jobs):
        path = snapshot / f"{i}_{job['name']}.sbatch"
        path.write_text(job["script"])
        cmd = ["sbatch", "--parsable"]
        if job["after"] is not None:
            cmd.append(f"--dependency={'aftercorr' if job.get('corr') else 'afterok'}:{ids[job['after']]}")
        out = subprocess.run([*cmd, str(path)], check=True, capture_output=True, text=True).stdout.strip()
        ids.append(out.split(";")[0])
        print(f"submitted {job['name']}: {ids[-1]}")
    print(f"snapshot: {snapshot}\nruns: {cfg.run_dir}/seed_<seed>  (seeds {cfg.experiment.seeds})")
    return ids
