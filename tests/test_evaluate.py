"""Tests for evaluate.py: it must score the same test split that training held out."""
import json
import subprocess
import sys
from pathlib import Path

from test_kaptcha_solver import tiny_data_dir

ROOT = Path(__file__).parent.parent


def test_evaluate_reproduces_the_test_score_training_recorded(tmp_path):
    data = tiny_data_dir(tmp_path)
    out = tmp_path / "run"
    train = subprocess.run(
        [sys.executable, str(ROOT / "kaptcha_solver.py"), "train", "--data", str(data),
         "--out", str(out), "--epochs", "1", "--batch-size", "8", "--device", "cpu"],
        capture_output=True, text=True, timeout=600,
    )
    assert train.returncode == 0, train.stderr
    recorded = json.loads((out / "metrics.json").read_text())["test"]

    run = subprocess.run(
        [sys.executable, str(ROOT / "evaluate.py"), str(out / "best.pt"),
         "--data", str(data), "--device", "cpu"],
        capture_output=True, text=True, timeout=300,
    )

    assert run.returncode == 0, run.stderr
    assert (f"test n=3  exact {recorded['exact']:.2%}  char {recorded['char_acc']:.2%}"
            in run.stdout)
