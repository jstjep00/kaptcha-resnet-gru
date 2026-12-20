<div align="center">

# kaptcha-resnet-gru

**End-to-end captcha recognition with the ResNet-GRU network of Shu & Xu (IEEE IMCEC 2019), reimplemented in PyTorch.**
**It reads all 471 held-out real-world captchas correctly.**

[![tests](https://github.com/jstjep00/kaptcha-resnet-gru/actions/workflows/tests.yml/badge.svg)](https://github.com/jstjep00/kaptcha-resnet-gru/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-3776ab?logo=python&logoColor=white)
![pytorch](https://img.shields.io/badge/PyTorch-2.14-ee4c2c?logo=pytorch&logoColor=white)
[![paper](https://img.shields.io/badge/paper-10.1109%2FIMCEC46724.2019.8983895-00629b)](https://doi.org/10.1109/IMCEC46724.2019.8983895)
[![W&B](https://img.shields.io/badge/Weights_&_Biases-tracked-ffbe00?logo=weightsandbiases&logoColor=black)](https://forge.coreweave.com/wandb/jstjep00-none/kaptcha-solver)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/results-dark.svg">
  <img alt="Accuracy on held-out real captchas: paper 72.9%, this repo on real data only 74.7%, this repo with 60,000 generated captchas 100%" src="docs/figures/results-light.svg" width="860">
</picture>

</div>

## Highlights

- **Paper → code.** The paper's ResNet + two-layer GRU network (11.1 M parameters), rebuilt in PyTorch. Unit tests check every stage's output shape against the paper's Table II.
- **Real data alone tops out at 74.7%.** On 2,287 real captchas the model scores about what the paper did on its own real-world set (72.9% from 4,000 crawled captchas).
- **Synthetic data matched to production.** The real captchas' settings were worked out from their pixels: no border, a gray-to-white background gradient, stock fonts and JPEG quality 0.75. A multithreaded Java generator then rendered **60,000 matching captchas in 12 seconds**.
- **100% on real captchas it never saw.** Trained on real + generated data, the model reads **471/471** held-out real captchas and all **6,229** test images correctly. It needs **~21 ms per captcha on a laptop CPU**.
- **Tracked and tested.** Every epoch and the GPU's telemetry went to Weights & Biases, and 24 tests run in CI.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/samples-dark.png">
  <img alt="Twelve held-out test captchas, each with the text the model read and a check mark" src="docs/figures/samples-light.png" width="860">
</picture>

<sub>Held-out test captchas and what the model read (all correct). Images are 200×50, shown at 2×.</sub>

## The paper

> Y. Shu and Y. Xu, "End-to-End Captcha Recognition Using Deep CNN-RNN Network," *2019 IEEE 3rd Advanced Information Management, Communicates, Electronic and Automation Control Conference (IMCEC)*, pp. 54–58, 2019. [doi:10.1109/IMCEC46724.2019.8983895](https://doi.org/10.1109/IMCEC46724.2019.8983895)

The paper builds its datasets with Google's [kaptcha](https://code.google.com/archive/p/kaptcha/) library, noting that it "has stopped maintenance. However, there are still many online websites using this project to generate captcha for website security protection." Its model, in the authors' words:

> "The CNN-RNN model first constructs a deep residual convolutional neural network based on the residual network structure to accurately extract the input captcha picture features. Then, through the constructed variant RNN network, that is, the two-layer GRU network, the deep internal features of the captcha are extracted, and finally, the output sequence is the 4-character captcha."

The authors report 99.67% on generated water-ripple captchas, and this on real ones:

> "And experiment on the few samples dataset which only has 4000 training samples also shows an accuracy of 72.9 % and a certain generalization ability."

This project starts at that real-world gap and closes it.

| | Shu & Xu 2019 | This repo |
|---|---|---|
| Framework | Keras | PyTorch 2.14 |
| Captchas | 4 characters, 36 classes | 5 characters, 20 classes (kaptcha's stock character set) |
| Input | 50 × 100 (implied by Table II's feature maps) | 50 × 200 grayscale, kaptcha's native size |
| Real-world training data | 4,000 crawled | 2,287 real (2018) |
| Synthetic training data | 50,000 per style | 60,000, matched to the real captchas |
| GPU | GTX 670 | GTX 1060 6 GB |
| **Real-world accuracy** | **72.9%** | **100%** (471/471) |

## How it works

```mermaid
flowchart LR
    A["captcha<br/>1 × 50 × 200"] --> B["conv 7×7, 64, stride 2<br/>max-pool 3×3, stride 2"]
    B --> C["stage 1<br/>3 bottlenecks → 256"]
    C --> D["stage 2<br/>4 bottlenecks → 512"]
    D --> E["stage 3<br/>3 bottlenecks → 1024"]
    E --> F["global average pool<br/>1024"]
    F --> G["repeat once<br/>per character (×5)"]
    G --> H["GRU 128<br/>× 2 layers"]
    H --> I["shared linear + softmax<br/>at each position"]
    I --> J(["7g32f"])
```

The network follows the paper's Table II and Fig. 2:

- **CNN: ResNet-style bottleneck stages (3, 4 and 3 blocks).** The first block of each stage has a 3×3 convolution shortcut and puts its stride on the first 1×1 convolution, as in the paper's "Block-I". Batch normalisation follows every convolution.
- **RNN: two GRU layers with 128 units.** The pooled 1024-dimensional image vector is repeated once per character position. The GRU turns the repeats into five position-aware states.
- **Output: one 20-way softmax per position, trained with cross-entropy.** There is no CTC, because kaptcha captchas always have the same length.

| Layer | Output (C × H × W) for a 50 × 200 captcha |
|---|---|
| conv 7×7 / 2 | 64 × 25 × 100 |
| max-pool 3×3 / 2 | 64 × 13 × 50 |
| stage 1 | 256 × 13 × 50 |
| stage 2 | 512 × 7 × 25 |
| stage 3 | 1024 × 4 × 13 |
| GRU + linear | 5 × 20 (one distribution per character) |

## Closing the gap with synthetic data

The 2,287 real captchas were collected in 2018 from a production site running kaptcha. They are not part of this repo. The baseline trained on them overfits (see the loss curve below): training loss falls to 0.008 while validation loss stalls near 0.2.

Instead of collecting more, [`generator/`](generator) renders captchas that match them, using the same kaptcha code (vendored from [nuvo-io/kaptcha](https://github.com/nuvo-io/kaptcha), Apache-2.0). Reading the real images showed:

- **Size and border:** 200 × 50 with no border (`kaptcha.border=no`).
- **Background:** stock gradient from light gray (~193) on the left to white (~252) on the right.
- **Noise and distortion:** stock noise line and water-ripple distortion.
- **File format:** JPEG at ImageIO's default quality of 0.75, which is what the kaptcha servlet writes. The real images' quantisation tables match it exactly.

| Pixel statistic | Real (2,287) | Generated (60,000) |
|---|---|---|
| mean brightness | 175.8 | 176.7 |
| top row | 220.5 | 220.6 |
| left column | 193.2 | 193.2 |
| right column | 252.2 | 252.2 |
| dark "ink" pixels (< 80) | 18.8% | 18.6% |

The generator runs on every core and names each file by its text. It never reuses a label already on disk, so every image is a unique, correctly labelled sample: **60,000 images in 12.1 s (≈ 5,000 images/s)** on a 20-core server.

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/training-dark.svg">
  <img alt="Validation accuracy and loss per epoch for both runs" src="docs/figures/training-light.svg" width="900">
</picture>

| Run | Training data | Real captchas held out | All held-out test images |
|---|---|---|---|
| Shu & Xu 2019, ResNet-GRU | 4,000 crawled | 72.9% of 1,000 | 99.67% on generated water ripple (separate 50,000-image set) |
| `baseline-2287` | 2,287 real | 74.7% exact, 93.4% per character (229) | — |
| `full-62287` | 2,287 real + 60,000 generated | **100%** (471/471, val + test) | **100%** (6,229) |

- **Speed of convergence.** With matched synthetic data the model reaches 96.6% validation accuracy after 2 epochs and 100% after 7. It stays at 100% from epoch 19.
- **Stopping.** Training was stopped by hand after epoch 26, once only the loss was still improving. The best checkpoint is from epoch 25 (validation loss 4 × 10⁻⁵).
- **Splits.** Both runs use a seeded 80/10/10 train/validation/test split. [`evaluate.py`](evaluate.py) rebuilds it, so the published test numbers can be checked.

### Training on a GTX 1060 (Weights & Biases)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/gpu-dark.svg">
  <img alt="GPU utilization, temperature, power draw and memory during the full training run" src="docs/figures/gpu-light.svg" width="900">
</picture>

- **Runs:** [`full-62287`](https://forge.coreweave.com/wandb/jstjep00-none/kaptcha-solver/runs/xy3fjosy) and [`baseline-2287`](https://forge.coreweave.com/wandb/jstjep00-none/kaptcha-solver/runs/0dgqjvx2).
- **Load:** the GPU stayed at 99% for the whole run, with 2.9 of its 6 GB in use.
- **Speed:** 169 s per epoch over 49,829 images, about 295 images/s. That is 6.24 GFLOP per image for the forward and backward pass.
- **Data:** the figures are drawn from [`docs/data/runs.json`](docs/data/runs.json), exported from W&B and the training logs.

> Pascal GPUs (GTX 10xx) need PyTorch's CUDA 12.6 wheels (`--index-url https://download.pytorch.org/whl/cu126`). Newer CUDA builds no longer ship sm_6x kernels.

## Quick start

```bash
git clone https://github.com/jstjep00/kaptcha-resnet-gru && cd kaptcha-resnet-gru
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Read captchas with the trained model

```bash
curl -LO https://github.com/jstjep00/kaptcha-resnet-gru/releases/latest/download/kaptcha-resnet-gru.pt
python kaptcha_solver.py predict --model kaptcha-resnet-gru.pt tests/fixtures/*.jpg
# tests/fixtures/3neax.jpg    3neax
# tests/fixtures/48a3d.jpg    48a3d
# ...
```

From Python:

```python
import kaptcha_solver as ks

model, vocab = ks.load_checkpoint("kaptcha-resnet-gru.pt")    # add device="cuda" for a GPU
print(ks.predict(model, ks.load_images(["captcha.jpg"]), vocab))  # ['7g32f']
```

Checkpoints load with `torch.load(..., weights_only=True)`, so a model file cannot run code on your machine.

### Generate training data

```bash
generator/generate.sh data/synthetic 60000     # needs a JDK 11+; downloads one jar from Maven Central
```

Pass kaptcha settings through `JAVA_OPTS`, for example `JAVA_OPTS=-Dkaptcha.obscurificator.impl=io.nuvo.kaptcha.impl.ShadowGimpy` for the paper's "shadow" style. Extra arguments name folders whose labels must not be reused.

### Train

```bash
python kaptcha_solver.py train --data data/synthetic data/real --out runs/my-run \
    --wandb-project kaptcha-solver --wandb-name my-run    # W&B is optional
```

- **Optimizer:** Adam (lr 10⁻³, batch 64), halving the learning rate when validation loss plateaus.
- **Stopping:** after 10 epochs without improvement.
- **Output:** `runs/my-run/best.pt` and a `metrics.json` with every epoch and the test score.
- **Label length:** inferred from the file names. Labels of any other length are skipped.

### Evaluate

```bash
python evaluate.py runs/my-run/best.pt --data data/synthetic data/real
# test n=6229  exact 100.00%  char 100.00%  loss 0.00004
```

### Tests

```bash
pytest          # 24 tests; the generator tests need a JDK
```

The suite checks the network's feature maps against Table II, memorises a small batch, round-trips checkpoints, and runs the train → predict → evaluate CLI. It also checks what is sent to W&B, and that generated images are 200 × 50 JPEGs with unique labels.

## Repository layout

```
kaptcha_solver.py        model (Table II), data loading, training, prediction, CLI
evaluate.py              score a checkpoint on its held-out test split
generator/
  DatasetGenerator.java  multithreaded kaptcha renderer, unique labels
  generate.sh            fetches the jhlabs jar, compiles, runs
  kaptcha/               vendored nuvo-io/kaptcha sources (Apache-2.0)
tests/                   pytest suite + 32 generated fixture captchas
docs/
  data/runs.json         epoch history and GPU telemetry of both runs
  make_figures.py        redraws every figure in this README (light and dark)
```

## Responsible use

This is a reproduction of published research. Its result is a security finding: kaptcha's stock configuration no longer stops automated reading, even with limited real data, so sites still using it should move to a modern challenge. Do not use this project against systems you are not authorised to test.

## Citation

```bibtex
@inproceedings{shu2019captcha,
  author    = {Shu, Yujin and Xu, Yongjin},
  title     = {End-to-End Captcha Recognition Using Deep {CNN-RNN} Network},
  booktitle = {2019 IEEE 3rd Advanced Information Management, Communicates, Electronic
               and Automation Control Conference (IMCEC)},
  pages     = {54--58},
  year      = {2019},
  doi       = {10.1109/IMCEC46724.2019.8983895}
}
```

## License

MIT for this repository's code ([LICENSE](LICENSE)). The vendored kaptcha sources in `generator/kaptcha/` are Apache-2.0 ([notice](generator/kaptcha/NOTICE.md)).
