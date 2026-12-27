#!/usr/bin/env python3
"""Plot empirical seed hit/miss surfaces from INDELible true alignments.

References:
  Gotea V, Veeramachaneni V, Makalowski W (2003). Mastering seeds for
  genomic size nucleotide BLAST searches. Nucleic Acids Research 31:6935-6941.
  https://doi.org/10.1093/nar/gkg886 (ungapped theoretical model)

  Fletcher W, Yang Z (2009). INDELible: A Flexible Simulator of Biological
  Sequence Evolution. Molecular Biology and Evolution 26:1879-1888.
  https://doi.org/10.1093/molbev/msp098 (simulator used here)

Requires INDELible 1.03, NumPy, and Matplotlib. For example:
  python scripts/plot_indelible_seed_surfaces.py --indelible /path/to/indelible --out-dir seed-demo
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
from pathlib import Path
import re
import subprocess
import tempfile

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter


DISTANCES = tuple(round(0.12 + 0.04 * j, 2) for j in range(28))
ROOT_LENGTHS = tuple(range(900, 3001, 150))
IDENTITIES = np.arange(40, 85.01, 2.5)
LENGTHS = np.arange(1000, 3001, 250)


def control_text(root_length, replicates):
    text = [
        "[TYPE] NUCLEOTIDE 2", "[SETTINGS]", "[output] FASTA",
        "[insertaslowercase] FALSE", "[markdeletedinsertions] FALSE",
        f"[randomseed] {192137 + root_length}", "[MODEL] jc_gap", "[submodel] JC",
        "[indelmodel] NB 0.8 1", "[insertrate] 0.01", "[deleterate] 0.01",
    ]
    for j, d in enumerate(DISTANCES):
        text.append(f"[TREE] tree{j} (A:{d / 2:.4f},B:{d / 2:.4f});")
    for j in range(len(DISTANCES)):
        text.append(f"[PARTITIONS] p{j} [tree{j} jc_gap {root_length}]")
    return "\n".join(text + ["[EVOLVE]"] + [
        f"p{j} {replicates} t{j:02d}" for j in range(len(DISTANCES))
    ]) + "\n"


def fasta_records(path):
    with path.open("rb") as handle:
        name = None
        chunks = []
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(b">"):
                if name is not None:
                    yield name, b"".join(chunks).upper()
                name = line[1:].split()[0]
                chunks = []
            elif name is not None:
                chunks.append(line)
        if name is not None:
            yield name, b"".join(chunks).upper()


def simulate_root(root_length, replicates, executable, controls, word_size):
    control = control_text(root_length, replicates)
    (controls / f"root_{root_length}.txt").write_text(control, encoding="ascii")
    rows = []
    example = None
    run_match = re.compile(rb"\x01{" + str(word_size).encode("ascii") + rb"}")
    with tempfile.TemporaryDirectory(prefix=f"indelible_{root_length}_") as tmp:
        work = Path(tmp)
        (work / "control.txt").write_text(control, encoding="ascii")
        with (controls / f"root_{root_length}.log").open("wb") as log:
            subprocess.run([str(executable)], cwd=work, stdout=log, stderr=subprocess.STDOUT, check=True)

        for j, distance in enumerate(DISTANCES):
            truth = fasta_records(work / f"t{j:02d}_TRUE.fas")
            observed = 0
            for replicate, ((name_a, ref), (name_b, query)) in enumerate(zip(truth, truth, strict=True), 1):
                if {name_a, name_b} != {b"A", b"B"} or len(ref) != len(query):
                    raise ValueError(f"Invalid true alignment at root {root_length}, distance {distance}")
                if re.search(rb"[^ACGT-]", ref) or re.search(rb"[^ACGT-]", query):
                    raise ValueError("Unexpected character in true alignment")
                a, b = (np.frombuffer(seq, dtype=np.uint8) for seq in (ref, query))
                gap_a, gap_b = a == ord("-"), b == ord("-")
                keep = ~(gap_a & gap_b)
                length = int(keep.sum())
                gaps = int(np.logical_xor(gap_a, gap_b).sum())
                matches = ((a == b) & ~gap_a)[keep]
                nmatch = int(matches.sum())
                hit = int(run_match.search(matches.tobytes()) is not None)
                rows.append((root_length, distance, replicate, length, nmatch, gaps, hit))
                observed += 1
                if length and gaps:
                    score = abs(100 * nmatch / length - 65) + abs(length - 1000) / 100
                    if example is None or score < example[0]:
                        example = (score, name_a, ref, name_b, query, length, nmatch, gaps, hit)
            if observed != replicates:
                raise ValueError(f"Root {root_length}, distance {distance}: {observed} of {replicates} replicates")
    print(f"INDELible root {root_length}: {len(rows):,} true alignments verified", flush=True)
    return rows, example


def make_plot(hit, missed, output, word_size):
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "DejaVu Sans"],
        "font.size": 15, "axes.labelsize": 16, "xtick.labelsize": 15, "ytick.labelsize": 15,
        "pdf.fonttype": 42,
    })
    x, y = np.meshgrid(IDENTITIES, LENGTHS / 1000)
    fig = plt.figure(figsize=(17, 7.4), facecolor="white")
    for panel, (values, title, cmap, zlabel) in enumerate([
        (hit, "A   Probability of finding a seed", "viridis", "Seed-hit probability"),
        (missed, "B   Probability of missing all seeds", "magma", "Missed-seed probability"),
    ], 1):
        ax = fig.add_subplot(1, 2, panel, projection="3d")
        surf = ax.plot_surface(x, y, values, cmap=cmap, norm=mpl.colors.Normalize(0, 1),
                               linewidth=0, antialiased=True, rasterized=True)
        ax.set_title(title, fontsize=18, fontweight="bold", pad=18)
        ax.set_xlabel("True gapped identity (%)", labelpad=17)
        ax.set_ylabel("True alignment length (kb)", labelpad=18)
        ax.set_zlabel(zlabel, labelpad=18)
        ax.set(xlim=(40, 85), ylim=(1, 3), zlim=(0, 1), yticks=[1, 1.5, 2, 2.5, 3])
        ax.tick_params(axis="both", labelsize=15)
        ax.xaxis.set_tick_params(pad=10)
        ax.yaxis.set_tick_params(pad=10)
        ax.zaxis.set_tick_params(labelsize=15)
        ax.zaxis.set_major_locator(MultipleLocator(0.25))
        ax.zaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.view_init(elev=25, azim=-130)
        ax.set_box_aspect((1.25, 1.0, 0.85), zoom=0.88)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.set_facecolor((0.96, 0.97, 0.98, 1.0))
            axis._axinfo["grid"]["color"] = (0.78, 0.8, 0.82, 0.5)
        colorbar = fig.colorbar(surf, ax=ax, shrink=0.55, pad=0.09, aspect=20)
        colorbar.set_ticks([0, 0.25, 0.5, 0.75, 1])
        colorbar.ax.tick_params(labelsize=15)
    fig.subplots_adjust(left=0.08, right=0.96, bottom=0.08, top=0.92, wspace=0.25)
    fig.savefig(output / f"indelible_seed_w{word_size}_3d.pdf", dpi=300, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--indelible", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=400)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--word-size", type=int, default=11)
    args = parser.parse_args()
    if min(args.replicates, args.jobs, args.word_size) < 1:
        parser.error("replicates, jobs and word size must be positive")

    output = args.out_dir.resolve()
    controls = output / "controls"
    controls.mkdir(parents=True, exist_ok=True)
    executable = args.indelible.resolve(strict=True)
    rows = []
    examples = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [pool.submit(simulate_root, n, args.replicates, executable, controls, args.word_size)
                for n in ROOT_LENGTHS]
        for job in jobs:
            observations, example = job.result()
            rows.extend(observations)
            if example is not None:
                examples.append(example)

    with gzip.open(output / "true_alignment_metrics.tsv.gz", "wt", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["root_length", "pairwise_branch_length", "replicate", "alignment_columns",
                         "matching_columns", "gap_columns", "seed_hit"])
        writer.writerows(rows)
    if examples:
        _, a, ref, b, query, length, nm, gaps, hit = min(examples)
        (output / "example_true_alignment.fasta").write_bytes(b">" + a + b"\n" + ref + b"\n>" + b + b"\n" + query + b"\n")
        print(f"Example: {nm}/{length} matches, {gaps} gap columns, seed_hit={hit}")

    data = np.array(rows)
    length = data[:, 3]
    identity = np.divide(100 * data[:, 4], length, out=np.full(len(data), np.nan), where=length > 0)
    selected = (length >= 1000) & (length <= 3000) & (identity >= 40) & (identity <= 85)
    length, identity, data = length[selected], identity[selected], data[selected]
    iy = np.searchsorted((LENGTHS[:-1] + LENGTHS[1:]) / 2, length, side="right")
    ix = np.searchsorted((IDENTITIES[:-1] + IDENTITIES[1:]) / 2, identity, side="right")
    cell = iy * len(IDENTITIES) + ix
    shape = (len(LENGTHS), len(IDENTITIES))

    def bin_sum(weights=None):
        return np.bincount(cell, weights=weights, minlength=np.prod(shape)).reshape(shape)

    n = bin_sum()
    hits = bin_sum(data[:, 6]).astype(int)
    with np.errstate(divide="ignore", invalid="ignore"):
        hit = hits / n
        missed = (n - hits) / n
        average_identity = bin_sum(identity) / n
        average_length = bin_sum(length) / n
        average_gaps = bin_sum(100 * data[:, 5] / length) / n
    with (output / "seed_probability_surface.tsv").open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["identity_bin_center_percent", "length_bin_center_bp", "pairs", "hits",
                         "hit_probability", "miss_probability", "mean_true_identity_percent",
                         "mean_true_alignment_columns", "mean_gap_percent"])
        for index in np.ndindex(shape):
            i, j = index
            writer.writerow([IDENTITIES[j], LENGTHS[i], n[index], hits[index], hit[index], missed[index],
                             average_identity[index], average_length[index], average_gaps[index]])
    make_plot(np.where(n >= 30, hit, np.nan), np.where(n >= 30, missed, np.nan), output, args.word_size)
    print(f"{len(rows):,} generated, {len(data):,} plotted; bin sizes {n.min()}-{n.max()}; "
          f"{np.count_nonzero(n < 30)} bins below 30 replicates.")


if __name__ == "__main__":
    main()
