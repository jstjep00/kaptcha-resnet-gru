"""Score a checkpoint on the test split that `kaptcha_solver.py train` held out.

The split is rebuilt exactly as training builds it (same folders, label length,
fractions and seed), so the score is on images the model never trained on.

    python evaluate.py runs/resnet_gru/best.pt --data data/synthetic
"""
import argparse
from collections import Counter

import kaptcha_solver as ks


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--data", nargs="+", required=True, help="the folder(s) training used")
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--test-frac", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto", help="auto, cpu or cuda")
    a = p.parse_args(argv)

    samples = [s for folder in a.data for s in ks.scan_samples(folder)]
    length = Counter(len(label) for _, label in samples).most_common(1)[0][0]
    samples = [s for s in samples if len(s[1]) == length]
    _, _, test = ks.split_samples(samples, a.val_frac, a.test_frac, a.seed)

    device = ks.pick_device(a.device)
    model, vocab = ks.load_checkpoint(a.model, device)
    images, targets = ks.to_tensors(test, vocab)
    loss, result = ks.evaluate(model, images, targets, vocab, device)
    print(f"test n={len(test)}  exact {result['exact']:.2%}  "
          f"char {result['char_acc']:.2%}  loss {loss:.5f}")


if __name__ == "__main__":
    main()
