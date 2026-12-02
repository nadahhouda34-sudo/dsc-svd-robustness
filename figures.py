"""Single entry point that regenerates every figure.

Usage (from the repository root):
    python figures.py

Planned figures:
    (a) fig_curves.png       AIF, tissue curve and noisy signal
    (b) fig_bias_vs_snr.png  CBF bias vs SNR for several P
    (c) fig_bias_variance.png bias/variance trade-off vs P
"""

import os

import config as cfg


def main():
    """Create the output folders, then build every figure (added step by step)."""
    os.makedirs(cfg.FIG_DIR, exist_ok=True)
    os.makedirs(cfg.RESULTS_DIR, exist_ok=True)
    print("Step 0: output folders ready, no figure implemented yet.")


if __name__ == "__main__":
    main()
