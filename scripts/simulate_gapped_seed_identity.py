#!/usr/bin/env python3
"""Simulate DNA alignments with exact known identity, including gap columns.

References:
  Gotea V, Veeramachaneni V, Makalowski W (2003). Mastering seeds for
  genomic size nucleotide BLAST searches. Nucleic Acids Research 31:6935-6941.
  https://doi.org/10.1093/nar/gkg886 (IID baseline plotted here)

  Mak D, Gelfand Y, Benson G (2006). Indel seeds for homology search.
  Bioinformatics 22:e341-e349. https://doi.org/10.1093/bioinformatics/btl263
  (background on gaps and seeding; this script tests contiguous seeds only)

Requires NumPy and Matplotlib. For example:
  python scripts/simulate_gapped_seed_identity.py --out-dir gapped-seed-demo
"""

import argparse
import csv
import math
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt


MODELS = (
    ("ungapped", "Ungapped", 0, 1, "#337ab4", "o"),
    ("single", "5% gaps, 1-base events", 50, 1, "#dc7159", "x"),
    ("blocks", "5% gaps, 5-base events", 50, 5, "#31966b", "s"),
)
BASES = np.frombuffer(b"ACGT-", dtype=np.uint8)


def simulate(rng, count, nmatch, gap_columns, gap_size, length=1000):
    """Randomize alignment events, then generate actual nucleotide rows."""
    nmismatch = length - nmatch - gap_columns
    if nmismatch < 0 or gap_columns % (2 * gap_size):
        raise ValueError("Incompatible identity, gap count, or gap event length")
    events = gap_columns // (2 * gap_size)
    tokens = np.repeat(np.arange(4, dtype=np.uint8), [nmatch, nmismatch, events, events])
    shuffled = rng.permuted(np.broadcast_to(tokens, (count, len(tokens))), axis=1)
    if gap_size > 1:
        columns = np.repeat(shuffled.ravel(), np.where(shuffled.ravel() >= 2, gap_size, 1))
        columns = columns.reshape(count, length)
    else:
        columns = shuffled

    ref = rng.integers(0, 4, size=(count, length), dtype=np.uint8)
    query = ref.copy()
    substitutions = columns == 1
    query[substitutions] = (
        ref[substitutions] + rng.integers(1, 4, size=substitutions.sum(), dtype=np.uint8)
    ) % 4
    ref[columns == 2] = 4
    query[columns == 3] = 4
    exact = (ref == query) & (ref < 4)
    gaps = (ref == 4) | (query == 4)
    np.testing.assert_array_equal(exact.sum(axis=1), nmatch)
    np.testing.assert_array_equal(gaps.sum(axis=1), gap_columns)
    np.testing.assert_array_equal((~exact & ~gaps).sum(axis=1), nmismatch)
    assert not np.any((ref == 4) & (query == 4))
    return ref, query, exact


def seed_hits(matches, word_size):
    cumulative = np.pad(np.cumsum(matches, axis=1, dtype=np.int32), ((0, 0), (1, 0)))
    return np.any(cumulative[:, word_size:] - cumulative[:, :-word_size] == word_size, axis=1)


def fixed_count_probability(matches, units, word_size):
    # A nonmatch token breaks a seed whether it is one mismatch or a whole gap.
    breaks = units - matches
    total = math.comb(units, breaks)
    no_hit = sum((-1) ** j * math.comb(breaks + 1, j) * math.comb(units - j * word_size, breaks)
                 for j in range(min(breaks + 1, matches // word_size) + 1))
    return (total - no_hit) / total


def iid_probability(p, length, word_size):
    transition = np.zeros((word_size + 1, word_size + 1))
    transition[:word_size, 0] = 1 - p
    transition[np.arange(word_size), np.arange(1, word_size + 1)] = p
    transition[word_size, word_size] = 1
    return np.linalg.matrix_power(transition, length)[0, word_size]


def wilson(hits, replicates):
    z = 1.959963984540054
    p = hits / replicates
    weight = 1 + z * z / replicates
    mid = (p + z * z / (2 * replicates)) / weight
    half = z / weight * math.sqrt(p * (1 - p) / replicates + z * z / (4 * replicates**2))
    return max(0.0, min(mid - half, p)), min(1.0, max(mid + half, p))


def plot(rows, output, word_size):
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "DejaVu Sans"],
        "font.size": 18, "axes.labelsize": 20, "axes.grid": False, "pdf.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(7.2, 5.6), layout="constrained")
    for model, label, _, _, color, marker in MODELS:
        group = [row for row in rows if row["model"] == model]
        x = [row["identity_percent"] for row in group]
        y = np.array([row["hit_fraction"] for row in group]) * 100
        lower = np.array([row["wilson_low"] for row in group]) * 100
        upper = np.array([row["wilson_high"] for row in group]) * 100
        ax.errorbar(x, y, yerr=[y - lower, upper - y], color=color, marker=marker,
                    markersize=5, markerfacecolor="white", linewidth=1.25,
                    capsize=2, elinewidth=0.9, label=label)
    iid = [row for row in rows if row["model"] == "ungapped"]
    ax.plot([row["identity_percent"] for row in iid],
            [100 * row["iid_hit_probability"] for row in iid],
            linestyle="--", linewidth=1.2, color="0.3", label="Published IID model")
    ax.set(xlabel="Known gapped identity (%)", ylabel=f"Pairs with an exact {word_size}-base seed (%)",
           ylim=(0, 103), xlim=(44, 81), xticks=np.arange(45, 81, 5))
    ax.legend(loc="lower right", fontsize=13, frameon=False)
    fig.savefig(output)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=5000)
    parser.add_argument("--word-size", type=int, default=11)
    parser.add_argument("--rng-seed", type=int, default=10417)
    args = parser.parse_args()
    if args.replicates < 1 or not 1 <= args.word_size <= 1000:
        parser.error("replicates must be positive and word-size must be in [1, 1000]")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.rng_seed)
    rows = []
    for name, _, gap_columns, gap_size, _, _ in MODELS:
        gap_events = gap_columns // gap_size
        for nmatch in range(450, 801, 25):
            hits = 0
            for start in range(0, args.replicates, 256):
                count = min(args.replicates - start, 256)
                _, _, exact = simulate(rng, count, nmatch, gap_columns, gap_size)
                hits += int(seed_hits(exact, args.word_size).sum())
            low, high = wilson(hits, args.replicates)
            rows.append({
                "model": name, "identity_percent": nmatch / 10, "alignment_columns": 1000,
                "matches": nmatch, "substitutions": 1000 - nmatch - gap_columns,
                "gap_columns": gap_columns, "gap_events": gap_events, "replicates": args.replicates,
                "seed_size": args.word_size, "rng_seed": args.rng_seed, "hits": hits,
                "hit_fraction": hits / args.replicates, "wilson_low": low, "wilson_high": high,
                "exact_fixed_count_probability": fixed_count_probability(
                    nmatch, 1000 - gap_columns + gap_events, args.word_size,
                ),
                "iid_hit_probability": iid_probability(nmatch / 1000, 1000, args.word_size),
            })

    with (args.out_dir / "seed_hit_summary.tsv").open("w", newline="") as handle:
        table = csv.DictWriter(handle, fieldnames=rows[0], delimiter="\t", lineterminator="\n")
        table.writeheader()
        table.writerows(rows)
    plot(rows, args.out_dir / "gapped_seed_probability.pdf", args.word_size)

    ref, query, _ = simulate(rng, 1, 800, 50, 5)
    r, q = (BASES[row[0]].tobytes().decode("ascii") for row in (ref, query))
    (args.out_dir / "example_true_alignment.fasta").write_text(f">reference\n{r}\n>query\n{q}\n")
    for name, seq in (("reference", r), ("query", q)):
        (args.out_dir / f"example_{name}.fna").write_text(f">{name}\n{seq.replace('-', '')}\n")
    print(f"Verified exact identities in {sum(row['replicates'] for row in rows):,} DNA pairs.")
    for row in rows:
        if row["identity_percent"] in (55, 60, 65):
            print(f"{row['model']:8s} {row['identity_percent']:.0f}%: "
                  f"simulation {row['hit_fraction']:.4f}; exact {row['exact_fixed_count_probability']:.4f}; "
                  f"IID {row['iid_hit_probability']:.4f}")


if __name__ == "__main__":
    main()
