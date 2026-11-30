"""Work in progress: overlay one coefficient marginal from sampler checkpoints."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from kd_all_coefficients import NAMES

LABELS = [*NAMES[:29], "log elastic discrepancy"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--parameter", choices=LABELS, default=LABELS[0])
    parser.add_argument("--out", type=Path, default=Path("marginal.png"))
    args = parser.parse_args()
    coordinate = LABELS.index(args.parameter)
    densities = []
    for folder in args.runs:
        checkpoint = next((folder / name for name in ("posterior.npz", "checkpoint.npz", "prior.npz")
                           if (folder / name).is_file()), None)
        if checkpoint is None:
            parser.error(f"No samples in {folder}")
        with np.load(checkpoint) as saved:
            warmup = int(saved["warmup"]) if "warmup" in saved else 0
            q = saved["samples"][warmup:, ..., coordinate].ravel()
            weights = saved["weights"] if "weights" in saved else None
        densities.append((folder.name, q, weights))

    edges = np.histogram_bin_edges(np.concatenate([s[1] for s in densities]), bins=45)
    fig, ax = plt.subplots(layout="constrained")
    for name, draws, weights in densities:
        ax.hist(draws, bins=edges, weights=weights, density=True, histtype="step", label=name)
    ax.set(xlabel=f"{args.parameter} (prior-width units from KD center)", ylabel="Density",
           title="Sampler comparison · work in progress")
    ax.axvline(0, color=".45", linestyle="--", linewidth=1)
    ax.legend()
    fig.savefig(args.out, dpi=160)


if __name__ == "__main__":
    main()
