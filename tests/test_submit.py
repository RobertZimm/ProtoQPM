"""`protoqpm submit` against a fake sbatch (no cluster needed)."""
import os
import stat
from pathlib import Path

import yaml

from protoqpm.submit import submit

ROOT = Path(__file__).resolve().parents[1]


def _fake_sbatch(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "sbatch"
    log = tmp_path / "sbatch_calls.txt"
    script.write_text(f'#!/bin/bash\necho "$@" >> {log}\necho $((1000 + $(wc -l < {log})))\n')
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return bin_dir, log


def _launcher(tmp_path, cpu=True):
    launcher = yaml.safe_load((ROOT / "configs/slurm.example.yaml").read_text())
    launcher["snapshot_dir"] = str(tmp_path / "snap")
    launcher["log_dir"] = str(tmp_path / "logs")
    if not cpu:
        launcher.pop("cpu")
    path = tmp_path / "slurm.yaml"
    path.write_text(yaml.safe_dump(launcher))
    return path


def test_submit_split_stages(tmp_path, monkeypatch):
    bin_dir, log = _fake_sbatch(tmp_path)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    ids = submit(ROOT / "configs/cub_uncropped.yaml", _launcher(tmp_path), ["experiment.seeds=[1, 2, 3]"])
    assert ids == ["1001", "1002", "1003", "1004", "1005"]
    calls = log.read_text().splitlines()
    assert "--dependency" not in calls[0]
    assert "--dependency=afterok:1001" in calls[1]
    assert "--dependency=aftercorr:1002" in calls[2] and "--dependency=aftercorr:1003" in calls[3]
    assert "--dependency=aftercorr:1004" in calls[4]
    snap = next((tmp_path / "snap").iterdir())
    assert (snap / "code/protoqpm/train.py").is_file() and (snap / "config.yaml").is_file()
    cfg = yaml.safe_load((snap / "config.yaml").read_text())
    assert cfg["data"]["crop_to_bbox"] is False and cfg["data"]["root"] == "/data/CUB_200_2011"
    qpm = (snap / "2_pq_cub_uncropped_qpm.sbatch").read_text()
    assert "#SBATCH --partition=cpu" in qpm and "#SBATCH --array=0-2" in qpm
    assert "SEEDS=(1 2 3)" in qpm and "--stages qpm" in qpm
    finetune = (snap / "3_pq_cub_uncropped_finetune.sbatch").read_text()
    assert "#SBATCH --time=720" in finetune and "--stages finetune,projection" in finetune
    assert "--stages metrics" in (snap / "4_pq_cub_uncropped_metrics.sbatch").read_text()


def test_submit_without_cpu_runs_one_train_job(tmp_path, capsys):
    submit(ROOT / "configs/cub_uncropped.yaml", _launcher(tmp_path, cpu=False), dry_run=True)
    out = capsys.readouterr().out
    assert "pq_cub_uncropped_train" in out and "--stages dense,qpm,finetune,projection,metrics" in out
    assert "SEEDS=(2847391 6190452 3748291 9182736 5647382)" in out
    assert not (tmp_path / "snap").exists()
