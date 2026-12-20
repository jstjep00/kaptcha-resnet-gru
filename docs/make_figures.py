"""Draw the README figures from docs/data/ (light and dark versions of each).

    pip install matplotlib && python docs/make_figures.py
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

DOCS = Path(__file__).parent
ROOT = DOCS.parent
OUT = DOCS / "figures"
DATA = json.loads((DOCS / "data" / "runs.json").read_text())

# Reference data-viz palette; dark steps are validated against GitHub's dark surface.
THEMES = {
    "light": dict(surface="#ffffff", text="#191919", muted="#666666", grid="#e6e6e6",
                  axis="#bdbdbd", s1="#257de0", s2="#f47230", context="#9e9e9e"),
    "dark": dict(surface="#0d1117", text="#e6edf3", muted="#9198a1", grid="#262c36",
                 axis="#3d444d", s1="#338ced", s2="#e76624", context="#565e69"),
}
LINE = 1.5  # points: a 2px line in the SVG


def style(t):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "path",
        "svg.hashsalt": "kaptcha-resnet-gru",  # stable SVG ids: rebuilds are byte-identical
        "figure.facecolor": t["surface"], "axes.facecolor": t["surface"],
        "savefig.facecolor": t["surface"], "text.color": t["text"],
        "axes.labelcolor": t["muted"], "axes.edgecolor": t["axis"],
        "xtick.color": t["muted"], "ytick.color": t["muted"],
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": t["grid"], "grid.linewidth": 0.8,
        "axes.axisbelow": True, "axes.titlesize": 10.5, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.titlecolor": t["text"],
    })


def rounded_hbar(ax, y, width, height, color, radius_px=4):
    """A bar from x=0 with a rounded end at the data value and a square baseline."""
    fig = ax.figure
    fig.canvas.draw()
    bbox = ax.get_window_extent()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    x_per_px = (x1 - x0) / bbox.width
    y_per_px = abs(y1 - y0) / bbox.height
    rx, ry = radius_px * x_per_px, radius_px * y_per_px
    lo, hi = y - height / 2, y + height / 2
    vertices = [(0, lo), (width - rx, lo), (width, lo), (width, lo + ry), (width, hi - ry),
                (width, hi), (width - rx, hi), (0, hi), (0, lo)]
    codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO,
             MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO, MplPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MplPath(vertices, codes), facecolor=color, edgecolor="none"))


def results_figure(t):
    runs, paper = DATA["runs"], DATA["paper"]
    rows = [  # top to bottom
        ("Shu & Xu 2019, ResNet-GRU\n4,000 crawled captchas (other site, 4 chars)",
         paper["resnet_gru_accuracy_pct"]["crawled_real_site"], t["context"]),
        ("This repo, trained on\nthe 2,287 real captchas only",
         100 * runs["baseline-2287"]["test"]["exact"], t["context"]),
        ("This repo, + 60,000 generated\ncaptchas matched to the real ones",
         100 * runs["full-62287"]["real_captchas_held_out"]["exact"], t["s1"]),
    ]
    fig, ax = plt.subplots(figsize=(8.6, 2.9))
    ax.set_xlim(0, 112)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=t["text"])
    ax.tick_params(axis="y", length=0, pad=8)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    for i, (_, value, color) in enumerate(rows):
        rounded_hbar(ax, i, value, 0.46, color)
        ax.text(value + 1.5, i, f"{value:.1f}%", va="center", ha="left",
                color=t["text"], fontweight="bold" if i == len(rows) - 1 else "normal")
    fig.suptitle("Accuracy on real captchas held out from training (all characters right)",
                 x=0.01, ha="left", fontweight="bold", fontsize=11, color=t["text"])
    fig.text(0.01, 0.02, "Test sets: paper 1,000 crawled images; baseline 229 real images; "
             "final model 471 real images (val + test), 471/471 correct.",
             color=t["muted"], fontsize=8.5)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    return fig


def end_label(ax, x, y, text, color, t, dx=1.5, dy=0.0):
    ax.plot([x], [y], "o", color=color, markersize=6, markeredgecolor=t["surface"],
            markeredgewidth=1.5, zorder=5)
    ax.text(x + dx, y + dy, text, color=t["text"], va="center", ha="left", fontsize=9)


def training_figure(t):
    base = DATA["runs"]["baseline-2287"]["history"]
    full = DATA["runs"]["full-62287"]["history"]
    fig, (acc, loss) = plt.subplots(1, 2, figsize=(10.5, 3.7))
    series = [(base, t["s2"], "real only (2,287)"), (full, t["s1"], "real + generated (62,287)")]

    for h, color, _ in series:
        acc.plot([r["epoch"] for r in h], [100 * r["val_exact"] for r in h], color=color, lw=LINE)
        loss.plot([r["epoch"] for r in h], [r["val_loss"] for r in h], color=color, lw=LINE)
    acc.set(xlim=(0, 128), ylim=(0, 105), xlabel="epoch")
    acc.set_xticks([0, 25, 50, 75, 100])
    acc.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    acc.set_title("Validation accuracy (exact match)")
    end_label(acc, base[-1]["epoch"], 100 * base[-1]["val_exact"], "real only\n(2,287)", t["s2"], t)
    end_label(acc, full[-1]["epoch"], 100 * full[-1]["val_exact"],
              "real + generated (62,287)", t["s1"], t, dy=-6)

    loss.set_yscale("log")
    loss.set(xlim=(0, 128), xlabel="epoch")
    loss.set_xticks([0, 25, 50, 75, 100])
    loss.set_title("Validation loss (cross-entropy, log scale)")
    end_label(loss, base[-1]["epoch"], base[-1]["val_loss"], "real only\n(2,287)", t["s2"], t)
    end_label(loss, full[-1]["epoch"], full[-1]["val_loss"],
              "real + generated\n(62,287)", t["s1"], t)
    fig.tight_layout(w_pad=3)
    return fig


def gpu_figure(t):
    gpu = DATA["runs"]["full-62287"]["gpu"]
    minutes = [g["minutes"] for g in gpu]
    busy = [g for g in gpu if g["gpu_util_pct"] > 50]  # the training part, not start-up
    mean = lambda key: sum(g[key] for g in busy) / len(busy)  # noqa: E731
    panels = [
        ("gpu_util_pct", f"GPU utilization, mean {mean('gpu_util_pct'):.0f}%", (0, 105), "%"),
        ("temp_c", f"Temperature, peak {max(g['temp_c'] for g in gpu):.0f} °C", (20, 90), "°C"),
        ("power_w", f"Power draw, mean {mean('power_w'):.0f} W "
                    f"(dashed: {DATA['hardware']['power_limit_w']} W limit)", (0, 155), "W"),
        ("memory_gb", f"Memory allocated, {max(g['memory_gb'] for g in gpu):.1f} of 6 GB",
         (0, 6.4), "GB"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 5.0), sharex=True)
    for ax, (key, title, ylim, unit) in zip(axes.flat, panels):
        ax.plot(minutes, [g[key] for g in gpu], color=t["s1"], lw=LINE)
        ax.set_ylim(*ylim)
        ax.set_title(title)
        ax.set_ylabel(unit)
        if key == "power_w":
            limit = DATA["hardware"]["power_limit_w"]
            ax.axhline(limit, color=t["muted"], lw=1, ls=(0, (4, 3)))
    for ax in axes[1]:
        ax.set_xlabel("minutes into the run")
    fig.suptitle("GTX 1060 6 GB during the full training run (W&B system metrics)",
                 x=0.01, ha="left", fontweight="bold", fontsize=11, color=t["text"])
    fig.tight_layout(h_pad=1.5, w_pad=3)
    return fig


def samples_figure(t, cols=4, rows=3, scale=2):
    """Held-out generated test images with what the trained model read."""
    preds = {}
    with open(DOCS / "data" / "sample_predictions.tsv") as f:
        for name, text in csv.reader(f, delimiter="\t"):
            preds[name] = text
    names = sorted(preds)[:cols * rows]
    w, h, pad, label_h = 200 * scale, 50 * scale, 16, 34
    sheet = Image.new("RGB", (cols * (w + pad) + pad, rows * (h + label_h + pad) + pad), t["surface"])
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("DejaVuSansMono.ttf", 22)
    for i, name in enumerate(names):
        x = pad + (i % cols) * (w + pad)
        y = pad + (i // cols) * (h + label_h + pad)
        img = Image.open(ROOT / "tests" / "fixtures" / name).convert("RGB")
        sheet.paste(img.resize((w, h), Image.LANCZOS), (x, y))
        label = Path(name).stem
        mark = "✓" if preds[name] == label else "✗"
        draw.text((x + 4, y + h + 6), f"{preds[name]}  {mark}", fill=t["text"], font=font)
    return sheet


def main():
    OUT.mkdir(exist_ok=True)
    for mode, t in THEMES.items():
        style(t)
        for name, make in [("results", results_figure), ("training", training_figure),
                           ("gpu", gpu_figure)]:
            fig = make(t)
            fig.savefig(OUT / f"{name}-{mode}.svg", metadata={"Date": None})
            plt.close(fig)
        samples_figure(t).save(OUT / f"samples-{mode}.png", optimize=True)
    print("wrote", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
