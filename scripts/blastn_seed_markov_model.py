#!/usr/bin/env python3
"""Exact Markov-chain seed probabilities and Matplotlib 3D plots.

Reference: Gotea, Veeramachaneni & Makalowski (2003), NAR 31:6935-6941.
https://doi.org/10.1093/nar/gkg886

State s < w counts the trailing consecutive matches before any seed is found.
State w is absorbing: at least one exact contiguous w-base seed was found.
For a row probability vector, q(t+1) = q(t) @ M, q(0) = (1,0,...,0).
Therefore P(hit by n) = (M**n)[0,w], where ** denotes a MATRIX power.

Assumptions: an ungapped homologous alignment; independent match indicators
with constant probability p. Identity is a model parameter (expected fraction
of matching positions), not a fixed total number of observed matches. This
models initial seeding only, not BLAST extension, masking, or significance.

Install: python -m pip install numpy matplotlib
Run:     python blastn_seed_markov_model.py
Example: python blastn_seed_markov_model.py --seed-size 11 --outdir results
"""

from __future__ import annotations

import argparse
import csv
import os
import tempfile
from pathlib import Path

# Use a temporary cache unless the caller supplies an explicit configuration.
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "blastn_seed_markov_mplconfig"))

import numpy as np
import matplotlib

matplotlib.use("Agg")  # Generate figures without requiring a desktop session.
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MultipleLocator, PercentFormatter


def transition_matrix(identity: float, seed_size: int = 11) -> np.ndarray:
    """Return the row-stochastic (w+1)-state transition matrix M.

    M[s,0] = 1-p and M[s,s+1] = p, for 0 <= s < w;
    M[w,w] = 1. All other entries are zero.
    """
    if not 0.0 <= identity <= 1.0:
        raise ValueError("identity must be a probability between 0 and 1")
    if seed_size < 1:
        raise ValueError("seed_size must be a positive integer")
    matrix = np.zeros((seed_size + 1, seed_size + 1), dtype=float)
    matrix[:seed_size, 0] = 1.0 - identity
    matrix[np.arange(seed_size), np.arange(1, seed_size + 1)] = identity
    matrix[seed_size, seed_size] = 1.0
    return matrix


def seed_hit_probability(identity: float, length_bp: int, seed_size: int = 11) -> float:
    """Calculate P(hit) directly as (M to the power length_bp)[0,w]."""
    if length_bp < 0:
        raise ValueError("length_bp must be nonnegative")
    matrix = transition_matrix(identity, seed_size)
    return float(np.clip(np.linalg.matrix_power(matrix, length_bp)[0, seed_size], 0.0, 1.0))


def probability_surface(
    identities: np.ndarray, lengths_bp: np.ndarray, seed_size: int = 11
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate q(t+1)=q(t)M for every identity simultaneously.

    This sparse recurrence is equivalent to the full matrix power, but avoids
    recomputing powers at every length. Return arrays of shape
    (number of lengths, number of identities). Compute missed-seed probability
    directly from transient states, preserving precision when P(hit) is near 1.
    """
    identities = np.asarray(identities, dtype=float)
    lengths_bp = np.asarray(lengths_bp)
    if identities.ndim != 1 or identities.size == 0 or np.any((identities < 0) | (identities > 1)):
        raise ValueError("identities must be a nonempty 1D array in [0,1]")
    if lengths_bp.ndim != 1 or lengths_bp.size == 0:
        raise ValueError("lengths_bp must be a nonempty 1D integer array")
    if np.any(lengths_bp < 0) or np.any(lengths_bp != lengths_bp.astype(int)):
        raise ValueError("lengths_bp must contain nonnegative integers")
    if np.any(np.diff(lengths_bp) <= 0) or seed_size < 1:
        raise ValueError("lengths_bp must increase strictly and seed_size must be positive")
    lengths_bp = lengths_bp.astype(int)
    hit = np.empty((lengths_bp.size, identities.size))
    missed = np.empty_like(hit)
    state = np.zeros((identities.size, seed_size + 1))
    state[:, 0] = 1.0
    p = identities[:, None]
    next_output = 0
    for t in range(int(lengths_bp[-1]) + 1):
        if t == lengths_bp[next_output]:
            hit[next_output] = state[:, seed_size]
            missed[next_output] = state[:, :seed_size].sum(axis=1)
            next_output += 1
            if next_output == lengths_bp.size:
                break
        new_state = np.zeros_like(state)
        new_state[:, 0] = (1.0 - identities) * state[:, :seed_size].sum(axis=1)
        new_state[:, 1:seed_size] = p * state[:, :seed_size - 1]
        new_state[:, seed_size] = state[:, seed_size] + identities * state[:, seed_size - 1]
        state = new_state
    return np.clip(hit, 0.0, 1.0), np.clip(missed, 0.0, 1.0)


def validate_model(seed_size: int) -> None:
    """Check probability conservation, boundary cases, and matrix/DP agreement."""
    for p in (0.0, 0.4, 0.65, 1.0):
        np.testing.assert_allclose(transition_matrix(p, seed_size).sum(axis=1), 1.0)
        assert seed_hit_probability(p, seed_size - 1, seed_size) == 0.0
        np.testing.assert_allclose(seed_hit_probability(p, seed_size, seed_size), p ** seed_size)
    assert seed_hit_probability(0.0, 3000, seed_size) == 0.0
    assert seed_hit_probability(1.0, max(seed_size, 3000), seed_size) == 1.0
    identities = np.array([0.4, 0.5, 0.6, 0.65, 0.75, 0.85])
    lengths = np.array([1000, 2000, 3000])
    hit, missed = probability_surface(identities, lengths, seed_size)
    expected = np.array([[seed_hit_probability(p, int(n), seed_size) for p in identities] for n in lengths])
    np.testing.assert_allclose(hit, expected, atol=1e-11, rtol=0)
    np.testing.assert_allclose(hit + missed, 1.0, atol=1e-11, rtol=0)
    assert np.all(np.diff(hit, axis=0) >= -1e-12)
    assert np.all(np.diff(hit, axis=1) >= -1e-12)
    if seed_size == 11:
        np.testing.assert_allclose(seed_hit_probability(0.65, 1000), 0.9571568183048232, atol=1e-12)


def make_plot(identities, lengths_bp, hit, missed, seed_size, output_stem):
    """Save 3D surfaces with subpanel titles only, Helvetica, and larger fonts."""
    plt.rcParams.update({
        "font.family": "Helvetica", "font.sans-serif": ["Helvetica"],
        "font.size": 15, "axes.labelsize": 16,
        "xtick.labelsize": 15, "ytick.labelsize": 15,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    x, y = np.meshgrid(identities * 100.0, lengths_bp / 1000.0)
    fig = plt.figure(figsize=(17, 7.4), facecolor="white")
    for panel, (values, title, cmap, zlabel) in enumerate([
        (hit, "A   Probability of finding a seed", "viridis", "Seed-hit probability"),
        (missed, "B   Probability of missing all seeds", "magma", "Missed-seed probability"),
    ], start=1):
        ax = fig.add_subplot(1, 2, panel, projection="3d")
        surface = ax.plot_surface(x, y, values, cmap=cmap, norm=Normalize(0, 1),
                                  rcount=81, ccount=121, linewidth=0, antialiased=True,
                                  rasterized=True)
        ax.set_title(title, fontsize=18, fontweight="bold", pad=18)
        ax.set_xlabel("Nucleotide identity (%)", labelpad=17)
        ax.set_ylabel("Alignment length (kb)", labelpad=18)
        ax.set_zlabel(zlabel, labelpad=18)
        ax.tick_params(axis="both", labelsize=15)
        ax.xaxis.set_tick_params(pad=10)
        ax.yaxis.set_tick_params(pad=10)
        ax.zaxis.set_tick_params(labelsize=15)
        ax.set_xlim(identities[0] * 100, identities[-1] * 100)
        ax.set_ylim(lengths_bp[0] / 1000, lengths_bp[-1] / 1000)
        ax.set_zlim(0, 1)
        ax.set_yticks([1.0, 1.5, 2.0, 2.5, 3.0])
        ax.zaxis.set_major_locator(MultipleLocator(0.25))
        ax.zaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.view_init(elev=25, azim=-130)
        ax.set_box_aspect((1.25, 1.0, 0.85), zoom=0.88)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.set_facecolor((0.96, 0.97, 0.98, 1.0))
            axis._axinfo["grid"]["color"] = (0.78, 0.8, 0.82, 0.5)
        colorbar = fig.colorbar(surface, ax=ax, shrink=0.55, pad=0.09, aspect=20)
        colorbar.set_ticks([0, 0.25, 0.5, 0.75, 1])
        colorbar.ax.tick_params(labelsize=15)
        colorbar.ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    fig.subplots_adjust(left=0.08, right=0.96, bottom=0.08, top=0.92, wspace=0.25)
    fig.savefig(output_stem.with_suffix(".png"), dpi=240, facecolor="white")
    fig.savefig(output_stem.with_suffix(".pdf"), dpi=300, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed-size", type=int, default=11)
    parser.add_argument("--identity-min", type=float, default=0.40, help="Probability, e.g. 0.40")
    parser.add_argument("--identity-max", type=float, default=0.85)
    parser.add_argument("--identity-points", type=int, default=181)
    parser.add_argument("--outdir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    if not (0 <= args.identity_min < args.identity_max <= 1) or args.identity_points < 2 or args.seed_size < 1:
        parser.error("Use 0 <= identity-min < identity-max <= 1, identity-points >= 2, seed-size >= 1")
    args.outdir.mkdir(parents=True, exist_ok=True)
    validate_model(args.seed_size)
    identities = np.linspace(args.identity_min, args.identity_max, args.identity_points)
    lengths_bp = np.arange(1000, 3001, 25)
    hit, missed = probability_surface(identities, lengths_bp, args.seed_size)
    np.testing.assert_allclose(hit + missed, 1.0, atol=1e-11, rtol=0)
    stem = args.outdir / f"blastn_seed_w{args.seed_size}_3d"
    make_plot(identities, lengths_bp, hit, missed, args.seed_size, stem)
    csv_path = args.outdir / f"blastn_seed_w{args.seed_size}_probabilities.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["seed_size_nt", "alignment_length_bp", "identity_fraction", "identity_percent", "seed_hit_probability", "missed_seed_probability"])
        for i, length in enumerate(lengths_bp):
            for j, identity in enumerate(identities):
                writer.writerow([args.seed_size, int(length), f"{identity:.8f}", f"{identity*100:.6f}", f"{hit[i,j]:.16g}", f"{missed[i,j]:.16g}"])
    print("Validation passed: matrix powers, recurrence, boundary cases, monotonicity, probability conservation.")
    print(f"Computed {hit.size:,} probabilities; seed={args.seed_size}; alignment lengths=1000–3000 bp.")
    print("Identity       1000 bp       2000 bp       3000 bp")
    for identity in (0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75):
        values = [seed_hit_probability(identity, n, args.seed_size) for n in (1000, 2000, 3000)]
        print(f"{identity:6.0%}   " + "   ".join(f"{value:11.8f}" for value in values))
    for path in (stem.with_suffix(".png"), stem.with_suffix(".pdf"), csv_path):
        print(path.resolve())


if __name__ == "__main__":
    main()
