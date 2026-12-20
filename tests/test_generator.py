"""Tests for generator/generate.sh (DatasetGenerator.java). Skipped without a JDK."""
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

SCRIPT = Path(__file__).parent.parent / "generator" / "generate.sh"

pytestmark = pytest.mark.skipif(
    shutil.which("javac") is None and not os.environ.get("JAVA_HOME"),
    reason="needs a JDK",
)


def generate(out, count, *avoid, java_opts=""):
    env = {**os.environ, "JAVA_OPTS": java_opts}
    return subprocess.run(
        ["bash", str(SCRIPT), str(out), str(count), *map(str, avoid)],
        capture_output=True, text=True, timeout=300, env=env,
    )


def test_generates_200x50_jpegs_named_by_their_text(tmp_path):
    run = generate(tmp_path / "out", 40)
    assert run.returncode == 0, run.stderr

    files = sorted((tmp_path / "out").iterdir())
    assert len(files) == 40
    for f in files:
        assert re.fullmatch(r"[2345678abcdefgmnpwxy]{5}\.jpg", f.name), f.name
        img = Image.open(f)
        assert (img.format, img.size) == ("JPEG", (200, 50))

    pixels = np.stack([np.asarray(Image.open(f).convert("L"), float) for f in files])
    # no border: the top row and right column are background, not black
    assert pixels[:, 0, :].mean() > 180 and pixels[:, :, -1].mean() > 230


def test_never_reuses_a_label_already_on_disk(tmp_path):
    avoid = tmp_path / "existing"
    avoid.mkdir()
    for name in ("aa.jpg", "ab_1.png"):  # ab_1: a numbered duplicate of "ab"
        Image.new("RGB", (200, 50), "white").save(avoid / name)

    run = generate(
        tmp_path / "out", 2, avoid,
        java_opts="-Dkaptcha.textproducer.char.string=ab -Dkaptcha.textproducer.char.length=2",
    )

    assert run.returncode == 0, run.stderr
    assert sorted(f.name for f in (tmp_path / "out").iterdir()) == ["ba.jpg", "bb.jpg"]
