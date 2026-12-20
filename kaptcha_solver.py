"""Kaptcha solver: the ResNet-GRU network of Shu & Xu (2019).

Y. Shu, Y. Xu, "End-to-End Captcha Recognition Using Deep CNN-RNN Network",
IMCEC 2019, doi:10.1109/IMCEC46724.2019.8983895.

Each image's label is its file name: data/synthetic/22ne4.jpg reads "22ne4".

    python kaptcha_solver.py train --data data/synthetic --out runs/resnet_gru
    python kaptcha_solver.py predict --model runs/resnet_gru/best.pt some.jpg
"""
import argparse
import json
import os
import random
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
IMAGE_SIZE = (200, 50)  # (width, height): kaptcha's default
_LABEL_RE = re.compile(r"^([A-Za-z0-9]+)(?:_\d+)?$")


def label_from_filename(name):
    """Captcha text for an image file name, or None if it isn't a labelled image.

    A trailing "_<n>" (how some generators name repeated texts) is dropped.
    """
    path = Path(name)
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        return None
    match = _LABEL_RE.match(path.stem)
    return match.group(1) if match else None


def scan_samples(folder):
    """(path, label) for every labelled image in folder, sorted by file name.

    When the same captcha is saved as both .jpg and .png, only one is kept,
    so the copy can't land in the training set while its twin is tested.
    """
    by_stem = {}
    for path in sorted(Path(folder).iterdir()):
        label = label_from_filename(path.name)
        if label is not None:
            by_stem.setdefault(path.stem, (path, label))
    return [by_stem[stem] for stem in sorted(by_stem)]


def split_samples(samples, val_frac=0.1, test_frac=0.1, seed=0):
    """Shuffle with a fixed seed and cut into (train, val, test)."""
    shuffled = list(samples)
    random.Random(seed).shuffle(shuffled)
    n_val = round(len(shuffled) * val_frac)
    n_test = round(len(shuffled) * test_frac)
    test = shuffled[:n_test]
    val = shuffled[n_test:n_test + n_val]
    train = shuffled[n_test + n_val:]
    return train, val, test


def build_vocab(labels):
    """Every character used in the labels, sorted."""
    return "".join(sorted(set("".join(labels))))


def encode(label, vocab):
    return [vocab.index(ch) for ch in label]


def decode(indices, vocab):
    return "".join(vocab[i] for i in indices)


def score(predictions, truths):
    """Share of captchas read fully right, and of single characters read right."""
    exact = sum(p == t for p, t in zip(predictions, truths)) / len(truths)
    right = sum(a == b for p, t in zip(predictions, truths) for a, b in zip(p, t))
    return {"exact": exact, "char_acc": right / sum(len(t) for t in truths)}


def load_image(path, size=IMAGE_SIZE):
    """Grayscale image as a uint8 tensor shaped (1, height, width)."""
    img = Image.open(path).convert("L")
    if img.size != size:
        img = img.resize(size, Image.BILINEAR)
    return torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).unsqueeze(0)


def _conv_bn(cin, cout, kernel, stride=1):
    """Convolution followed by batch normalization (the paper puts BN after every conv)."""
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, stride=stride, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(cout),
    )


class Bottleneck(nn.Module):
    """Residual block of Fig. 2: 1x1 -> 3x3 -> 1x1 conv, output = 4 x width channels.

    Block-I (project=True) changes the channel count, so its shortcut is a
    3x3 conv as drawn in Fig. 2(a); Block-II passes the input straight through.
    A stride of 2 sits on the first 1x1 conv and on the shortcut.
    """

    def __init__(self, cin, width, stride=1, project=False):
        super().__init__()
        cout = width * 4
        self.body = nn.Sequential(
            _conv_bn(cin, width, 1, stride),
            nn.ReLU(inplace=True),
            _conv_bn(width, width, 3),
            nn.ReLU(inplace=True),
            _conv_bn(width, cout, 1),
        )
        self.shortcut = _conv_bn(cin, cout, 3, stride) if project else nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.body(x) + self.shortcut(x))


def _stage(cin, width, blocks, stride):
    layers = [Bottleneck(cin, width, stride, project=True)]
    layers += [Bottleneck(width * 4, width) for _ in range(blocks - 1)]
    return nn.Sequential(*layers)


class ResNetGRU(nn.Module):
    """Deep CNN-RNN of Shu & Xu (2019), Table II.

    Takes grayscale images scaled to [0, 1], shaped (batch, 1, height, width).
    Returns logits shaped (batch, length, num_classes): one prediction per character.
    """

    def __init__(self, num_classes, length):
        super().__init__()
        self.length = length
        self.conv1 = nn.Sequential(_conv_bn(1, 64, 7, stride=2), nn.ReLU(inplace=True))
        self.pool = nn.MaxPool2d(3, stride=2, padding=1)
        self.stage1 = _stage(64, 64, blocks=3, stride=1)
        self.stage2 = _stage(256, 128, blocks=4, stride=2)
        self.stage3 = _stage(512, 256, blocks=3, stride=2)
        self.gru = nn.GRU(1024, 128, num_layers=2, batch_first=True)
        self.fc = nn.Linear(128, num_classes)  # the same dense layer at every step

    def forward(self, x):
        x = self.stage3(self.stage2(self.stage1(self.pool(self.conv1(x)))))
        x = x.mean(dim=(2, 3))  # global average pool -> (batch, 1024)
        x = x.unsqueeze(1).repeat(1, self.length, 1)  # "Repeat": one copy per character
        x, _ = self.gru(x)
        return self.fc(x)


def to_input(images):
    """uint8 batch (batch, 1, H, W) -> float in [0, 1], what ResNetGRU expects."""
    return images.float().div_(255)


def train_step(model, optimizer, images, targets):
    """One optimizer step on a batch; targets are (batch, length) character indices."""
    model.train()
    logits = model(to_input(images))  # (batch, length, classes)
    loss = nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten())
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.no_grad()
def predict(model, images, vocab):
    model.eval()
    indices = model(to_input(images)).argmax(dim=-1)
    return [decode(row.tolist(), vocab) for row in indices]


def save_checkpoint(path, model, vocab):
    torch.save(
        {
            "state_dict": model.state_dict(),
            "vocab": vocab,
            "length": model.length,
            "image_size": list(IMAGE_SIZE),
        },
        path,
    )


def load_checkpoint(path, device="cpu"):
    """(model in eval mode, vocab) from a file written by save_checkpoint."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = ResNetGRU(num_classes=len(ckpt["vocab"]), length=ckpt["length"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt["vocab"]


def load_images(paths):
    """Stack images into one uint8 tensor (n, 1, H, W), decoding in parallel."""
    with ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 1)) as pool:
        return torch.stack(list(pool.map(load_image, paths)))


def to_tensors(samples, vocab):
    images = load_images([p for p, _ in samples])
    targets = torch.tensor([encode(label, vocab) for _, label in samples], dtype=torch.long)
    return images, targets


@torch.no_grad()
def evaluate(model, images, targets, vocab, device, batch_size=256):
    """(mean loss, score dict) over a whole split."""
    model.eval()
    total_loss, predictions = 0.0, []
    for start in range(0, len(images), batch_size):
        x = images[start:start + batch_size].to(device)
        y = targets[start:start + batch_size].to(device)
        logits = model(to_input(x))
        total_loss += nn.functional.cross_entropy(
            logits.flatten(0, 1), y.flatten(), reduction="sum").item()
        predictions += [decode(row.tolist(), vocab) for row in logits.argmax(dim=-1)]
    truths = [decode(row.tolist(), vocab) for row in targets]
    return total_loss / targets.numel(), score(predictions, truths)


def pick_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def start_wandb(args, metrics, model, device):
    """Start a Weights & Biases run. W&B samples GPU/CPU metrics on its own."""
    try:
        import wandb
    except ImportError:
        sys.exit("--wandb-project needs the wandb package: pip install wandb")
    config = {
        **metrics["args"],
        "samples": metrics["samples"],
        "vocab": metrics["vocab"],
        "parameters": sum(p.numel() for p in model.parameters()),
        "device": str(device),
        "paper": "Shu & Xu 2019, doi:10.1109/IMCEC46724.2019.8983895",
    }
    return wandb.init(project=args.wandb_project, name=args.wandb_name, config=config)


def cmd_train(args):
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    samples = [s for folder in args.data for s in scan_samples(folder)]
    length = Counter(len(label) for _, label in samples).most_common(1)[0][0]
    dropped = sum(len(label) != length for _, label in samples)
    samples = [s for s in samples if len(s[1]) == length]
    vocab = build_vocab(label for _, label in samples)
    train, val, test = split_samples(samples, args.val_frac, args.test_frac, args.seed)
    print(f"{len(samples)} images, {length} characters from {vocab!r} ({len(vocab)}); "
          f"left out {dropped} of other lengths. train/val/test = "
          f"{len(train)}/{len(val)}/{len(test)}. device: {device}", flush=True)

    t0 = time.time()
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = (
        to_tensors(split, vocab) for split in (train, val, test))
    print(f"loaded images in {time.time() - t0:.1f}s", flush=True)

    model = ResNetGRU(num_classes=len(vocab), length=length).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3)
    metrics = {
        "samples": {"train": len(train), "val": len(val), "test": len(test)},
        "vocab": vocab,
        "args": {k: v for k, v in vars(args).items() if k != "func"},
        "history": [],
    }
    best_loss, stale = float("inf"), 0
    run = start_wandb(args, metrics, model, device) if args.wandb_project else None

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        order = torch.randperm(len(x_train))
        train_loss = 0.0
        for start in range(0, len(order), args.batch_size):
            idx = order[start:start + args.batch_size]
            train_loss += train_step(model, optimizer, x_train[idx].to(device),
                                     y_train[idx].to(device)) * len(idx)
        train_loss /= len(order)
        val_loss, val_score = evaluate(model, x_val, y_val, vocab, device)
        scheduler.step(val_loss)

        record = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                  **{f"val_{k}": v for k, v in val_score.items()},
                  "lr": optimizer.param_groups[0]["lr"], "seconds": time.time() - t0}
        metrics["history"].append(record)
        if run:
            run.log(record, step=epoch)
        improved = val_loss < best_loss
        if improved:
            best_loss, stale = val_loss, 0
            save_checkpoint(out / "best.pt", model, vocab)
        else:
            stale += 1
        print(f"epoch {epoch:3d}  train {train_loss:.4f}  val {val_loss:.4f}  "
              f"val exact {val_score['exact']:.2%}  char {val_score['char_acc']:.2%}  "
              f"{record['seconds']:.0f}s{'  *best' if improved else ''}", flush=True)
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
        if stale >= args.patience:
            print(f"no val improvement for {args.patience} epochs, stopping", flush=True)
            break

    model, _ = load_checkpoint(out / "best.pt", device)
    _, metrics["test"] = evaluate(model, x_test, y_test, vocab, device)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if run:
        run.summary.update({f"test_{k}": v for k, v in metrics["test"].items()})
        run.finish()
    print(f"test (best model): exact {metrics['test']['exact']:.2%}  "
          f"char {metrics['test']['char_acc']:.2%}  -> {out / 'best.pt'}", flush=True)


def cmd_predict(args):
    device = pick_device(args.device)
    model, vocab = load_checkpoint(args.model, device)
    for start in range(0, len(args.images), 256):
        paths = args.images[start:start + 256]
        for path, text in zip(paths, predict(model, load_images(paths).to(device), vocab)):
            print(f"{path}\t{text}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="train on folders of labelled images")
    t.add_argument("--data", nargs="+", required=True, help="image folder(s)")
    t.add_argument("--out", required=True, help="folder for best.pt and metrics.json")
    t.add_argument("--epochs", type=int, default=100)
    t.add_argument("--batch-size", type=int, default=64)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--patience", type=int, default=10,
                   help="stop after this many epochs without val improvement")
    t.add_argument("--val-frac", type=float, default=0.1)
    t.add_argument("--test-frac", type=float, default=0.1)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default="auto", help="auto, cpu or cuda")
    t.add_argument("--wandb-project", help="log epochs (and GPU metrics) to this W&B project; "
                   "the key comes from WANDB_API_KEY or `wandb login`")
    t.add_argument("--wandb-name", help="W&B run name")
    t.set_defaults(func=cmd_train)

    p = sub.add_parser("predict", help="read captcha images with a trained model")
    p.add_argument("--model", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("images", nargs="+")
    p.set_defaults(func=cmd_predict)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
