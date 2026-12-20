"""Tests for kaptcha_solver (ResNet-GRU, Shu & Xu 2019)."""
from pathlib import Path

import pytest
from PIL import Image

import kaptcha_solver as ks

FIXTURES = Path(__file__).parent / "fixtures"  # 32 generated kaptcha images


def make_image(path, size=(200, 50), color=255):
    Image.new("RGB", size, (color, color, color)).save(path)
    return path


@pytest.mark.parametrize(
    "name, want",
    [
        ("22ne4.jpg", "22ne4"),
        ("22ne4.png", "22ne4"),
        ("22ne4_3.png", "22ne4"),  # Generator.java suffix for a repeated text
        ("22ne4_x.png", None),  # '_' that is not a numeric suffix
        ("notes.txt", None),
        ("skidanje_kaptchi.py", None),
    ],
)
def test_label_from_filename(name, want):
    assert ks.label_from_filename(name) == want


def test_scan_samples_keeps_one_file_per_image_and_skips_junk(tmp_path):
    make_image(tmp_path / "abcde.jpg")
    make_image(tmp_path / "abcde.png")  # same captcha saved twice: one sample
    make_image(tmp_path / "fghij.png")
    make_image(tmp_path / "fghij_1.png")  # a different image with the same text
    (tmp_path / "notes.txt").write_text("x")
    make_image(tmp_path / "bad_name.jpg")

    samples = ks.scan_samples(tmp_path)

    assert [label for _, label in samples] == ["abcde", "fghij", "fghij"]
    assert sorted(p.name for p, _ in samples)[1:] == ["fghij.png", "fghij_1.png"]


def test_split_samples_is_disjoint_complete_and_seeded():
    samples = [(Path(f"{i:05d}.jpg"), f"{i:05d}") for i in range(100)]

    train, val, test = ks.split_samples(samples, val_frac=0.1, test_frac=0.1, seed=1)

    assert (len(train), len(val), len(test)) == (80, 10, 10)
    assert sorted(train + val + test) == samples
    assert ks.split_samples(samples, 0.1, 0.1, seed=1) == (train, val, test)
    assert ks.split_samples(samples, 0.1, 0.1, seed=2)[2] != test


def test_build_vocab_is_sorted_unique_characters():
    assert ks.build_vocab(["b2a", "a3"]) == "23ab"


def test_encode_and_decode_use_vocab_positions():
    vocab = "2345678abcdefgmnpwxy"
    assert ks.encode("2a8y", vocab) == [0, 7, 6, 19]
    assert ks.decode([0, 7, 6, 19], vocab) == "2a8y"


def test_score_counts_whole_captchas_and_single_characters():
    result = ks.score(["abcde", "abcdx", "abxxx"], ["abcde", "abcde", "abcde"])
    assert result == {"exact": pytest.approx(1 / 3), "char_acc": pytest.approx(11 / 15)}


def test_load_image_gives_grayscale_uint8_height_by_width(tmp_path):
    img = Image.new("RGB", (200, 50), (255, 255, 255))
    img.putpixel((10, 20), (0, 0, 0))
    img.save(tmp_path / "a.png")

    t = ks.load_image(tmp_path / "a.png")

    assert tuple(t.shape) == (1, 50, 200)
    assert str(t.dtype) == "torch.uint8"
    assert (t[0, 20, 10].item(), t[0, 0, 0].item()) == (0, 255)


def test_load_image_resizes_other_sizes(tmp_path):
    make_image(tmp_path / "small.png", size=(100, 25))
    assert tuple(ks.load_image(tmp_path / "small.png").shape) == (1, 50, 200)


def test_model_feature_maps_match_paper_table_2():
    """Shu & Xu Table II, for their 100x50 input: (channels, height, width)."""
    import torch

    model = ks.ResNetGRU(num_classes=36, length=4).eval()
    x = torch.zeros(2, 1, 50, 100)
    want = [
        ("conv1", (64, 25, 50)),
        ("pool", (64, 13, 25)),
        ("stage1", (256, 13, 25)),
        ("stage2", (512, 7, 13)),
        ("stage3", (1024, 4, 7)),
    ]
    with torch.no_grad():
        for name, shape in want:
            x = getattr(model, name)(x)
            assert tuple(x.shape) == (2, *shape), name


def test_model_has_paper_block_counts_and_two_gru_layers():
    model = ks.ResNetGRU(num_classes=36, length=4)
    assert [len(model.stage1), len(model.stage2), len(model.stage3)] == [3, 4, 3]
    assert (model.gru.num_layers, model.gru.hidden_size) == (2, 128)


def test_model_reads_kaptcha_size_into_one_prediction_per_character():
    import torch

    model = ks.ResNetGRU(num_classes=20, length=5).eval()
    with torch.no_grad():
        out = model(torch.zeros(3, 1, 50, 200))
    assert tuple(out.shape) == (3, 5, 20)


VOCAB = "2345678abcdefgmnpwxy"


def tiny_batch(n=4):
    import torch

    samples = ks.scan_samples(FIXTURES)[:n]
    images = torch.stack([ks.load_image(p) for p, _ in samples])
    targets = torch.tensor([ks.encode(label, VOCAB) for _, label in samples])
    return images, targets, [label for _, label in samples]


def test_training_steps_memorise_a_tiny_batch():
    import torch

    torch.manual_seed(0)
    images, targets, labels = tiny_batch()
    model = ks.ResNetGRU(num_classes=len(VOCAB), length=5)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for _ in range(80):
        loss = ks.train_step(model, optimizer, images, targets)

    assert loss < 0.1
    assert ks.predict(model, images, VOCAB) == labels


def test_checkpoint_round_trip_keeps_weights_and_vocab(tmp_path):
    import torch

    torch.manual_seed(0)
    images, _, _ = tiny_batch(2)
    model = ks.ResNetGRU(num_classes=len(VOCAB), length=5).eval()
    ks.save_checkpoint(tmp_path / "m.pt", model, VOCAB)

    loaded, vocab = ks.load_checkpoint(tmp_path / "m.pt")

    assert vocab == VOCAB
    with torch.no_grad():
        assert torch.equal(loaded(ks.to_input(images)), model(ks.to_input(images)))


def tiny_data_dir(tmp_path):
    """30 fixture images plus one wrong-length label that training must skip."""
    import shutil

    data = tmp_path / "data"
    data.mkdir()
    for p, _ in ks.scan_samples(FIXTURES)[:30]:
        shutil.copy(p, data / p.name)
    make_image(data / "abc.png")
    return data


def test_cli_trains_then_predicts(tmp_path):
    import json
    import subprocess
    import sys

    data = tiny_data_dir(tmp_path)
    out = tmp_path / "run"
    script = str(Path(ks.__file__))

    run = subprocess.run(
        [sys.executable, script, "train", "--data", str(data), "--out", str(out),
         "--epochs", "1", "--batch-size", "8", "--device", "cpu"],
        capture_output=True, text=True, timeout=600,
    )
    assert run.returncode == 0, run.stderr

    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["samples"] == {"train": 24, "val": 3, "test": 3}
    assert len(metrics["history"]) == 1
    assert set(metrics["test"]) == {"exact", "char_acc"}

    image = sorted(data.glob("*.jpg"))[0]
    run = subprocess.run(
        [sys.executable, script, "predict", "--model", str(out / "best.pt"), str(image)],
        capture_output=True, text=True, timeout=120,
    )
    assert run.returncode == 0, run.stderr
    path, text = run.stdout.strip().split("\t")
    assert path == str(image)
    assert len(text) == 5 and set(text) <= set(VOCAB)


def test_cli_runs_with_real_wandb_offline(tmp_path):
    import os
    import subprocess
    import sys

    pytest.importorskip("wandb")
    data = tiny_data_dir(tmp_path)
    env = {**os.environ, "WANDB_MODE": "offline", "WANDB_DIR": str(tmp_path),
           "WANDB_SILENT": "true"}
    run = subprocess.run(
        [sys.executable, str(Path(ks.__file__)), "train", "--data", str(data),
         "--out", str(tmp_path / "run"), "--epochs", "2", "--batch-size", "8",
         "--device", "cpu", "--wandb-project", "kaptcha-test"],
        capture_output=True, text=True, timeout=600, env=env,
    )
    assert run.returncode == 0, run.stderr
    [run_dir] = (tmp_path / "wandb").glob("offline-run-*")
    assert list(run_dir.glob("run-*.wandb"))


class FakeRun:
    """Records what the trainer sends to a wandb run."""

    def __init__(self, **init_kwargs):
        self.init_kwargs = init_kwargs
        self.logged = []
        self.summary = {}
        self.finished = False

    def log(self, data, step=None):
        self.logged.append((step, dict(data)))

    def finish(self):
        self.finished = True


def test_train_sends_each_epoch_and_test_score_to_wandb(tmp_path, monkeypatch):
    import sys
    import types

    runs = []
    fake_wandb = types.SimpleNamespace(init=lambda **kw: runs.append(FakeRun(**kw)) or runs[-1])
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)

    ks.main(["train", "--data", str(tiny_data_dir(tmp_path)), "--out", str(tmp_path / "run"),
             "--epochs", "2", "--patience", "5", "--batch-size", "8", "--device", "cpu",
             "--wandb-project", "kaptcha", "--wandb-name", "baseline"])

    [run] = runs
    assert (run.init_kwargs["project"], run.init_kwargs["name"]) == ("kaptcha", "baseline")
    assert run.init_kwargs["config"]["samples"] == {"train": 24, "val": 3, "test": 3}
    assert [step for step, _ in run.logged] == [1, 2]
    assert {"epoch", "train_loss", "val_loss", "val_exact", "val_char_acc", "lr"} <= set(
        run.logged[-1][1])
    assert set(run.summary) == {"test_exact", "test_char_acc"}
    assert run.finished
