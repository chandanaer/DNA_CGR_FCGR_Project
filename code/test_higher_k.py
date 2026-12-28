
from pathlib import Path
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from Bio import SeqIO, Phylo
from Bio.Phylo.TreeConstruction import (
    DistanceMatrix,
    DistanceTreeConstructor
)
from scipy.spatial.distance import pdist, squareform


# PROJECT PATHS

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "datasets"
OUTPUT_DIR = BASE_DIR / "output" / "test_higher_k_results"

DATASETS = [
    "ecoli_shigella",
    "fish_mito",
    "mammal_mito",
    "yersinia"
]

CGR_K = 10
FCGR_K = 10

BASE_MAP = np.full(256, 255, dtype=np.uint8)

for i, base in enumerate("ACGT"):
    BASE_MAP[ord(base)] = i


# CGR AND FCGR FEATURE EXTRACTION

def extract_features(sequence, k, representation):

    size = 2 ** k

    sequence = sequence.upper().encode("ascii")
    encoded = BASE_MAP[np.frombuffer(sequence, dtype=np.uint8)]

    total = len(encoded) - k + 1

    if total <= 0:
        return np.zeros(size * size)

    x = np.zeros(total, dtype=np.int32)
    y = np.zeros(total, dtype=np.int32)
    valid = np.ones(total, dtype=bool)

    for i in range(k):

        bases = encoded[i:i + total]

        valid &= bases < 4

        x_bit = (bases == 2) | (bases == 3)
        y_bit = (bases == 1) | (bases == 2)

        x += x_bit.astype(np.int32) * (2 ** i)
        y += y_bit.astype(np.int32) * (2 ** i)

    indices = y[valid] * size + x[valid]

    features = np.bincount(
        indices,
        minlength=size * size
    ).astype(np.float64)

    if representation == "cgr":
        features = (features > 0).astype(np.float64)

    return features


# READ FASTA FILES

def process_fasta_file(filepath, k, representation):

    features = np.zeros(4 ** k, dtype=np.float64)

    for record in SeqIO.parse(str(filepath), "fasta"):

        features += extract_features(
            str(record.seq),
            k,
            representation
        )

    if features.sum() == 0:
        return None

    if representation == "cgr":
        features = (features > 0).astype(np.float64)
    else:
        features /= features.sum()

    return features


# PROCESS DATASET

def process_dataset(dataset_name, k, representation):

    folder = DATASET_DIR / dataset_name

    files = sorted([
        p for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in (
            ".fasta", ".fa", ".fna", ".fas"
        )
    ])

    names = []
    vectors = []
    used_names = set()

    for filepath in files:

        features = process_fasta_file(
            filepath, k, representation
        )

        if features is None:
            continue

        name = filepath.stem
        suffix = 1

        while name in used_names:
            name = f"{filepath.stem}_{suffix}"
            suffix += 1

        used_names.add(name)
        names.append(name)
        vectors.append(features)

    if len(names) < 2:
        return None, None

    return names, np.array(vectors)


# COSINE AND JACCARD DISTANCE

def calculate_distance_matrix(features, metric):

    if metric == "cosine":

        distances = squareform(
            pdist(features, metric="cosine")
        )

    elif metric == "jaccard":

        binary_features = features > 0

        distances = squareform(
            pdist(binary_features, metric="jaccard")
        )

    else:
        raise ValueError("Invalid distance metric")

    if not np.isfinite(distances).all():
        raise ValueError("Invalid distance values")

    distances = np.clip(distances, 0.0, 1.0)

    np.fill_diagonal(distances, 0.0)

    return distances


# UPGMA AND NEIGHBOUR JOINING

def construct_tree(names, distances, algorithm):

    lower_triangle = [
        [
            float(distances[i, j])
            for j in range(i + 1)
        ]
        for i in range(len(names))
    ]

    dm = DistanceMatrix(
        names=names,
        matrix=lower_triangle
    )

    constructor = DistanceTreeConstructor()

    if algorithm == "upgma":
        tree = constructor.upgma(dm)
        tree.rooted = True

    elif algorithm == "nj":
        tree = constructor.nj(dm)
        tree.rooted = False

    else:
        raise ValueError("Invalid tree algorithm")

    return tree


# SAVE DISTANCE MATRIX

def save_distance_matrix(folder, names, distances):

    folder.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(
        distances,
        index=names,
        columns=names
    )

    df.to_csv(folder / "distance_matrix.csv")


# SAVE PHYLOGENETIC TREE

def save_tree(
    folder,
    tree,
    names,
    representation,
    dataset,
    metric,
    algorithm
):

    folder.mkdir(parents=True, exist_ok=True)

    Phylo.write(
        tree,
        str(folder / "phylogenetic_tree.nwk"),
        "newick"
    )

    fig, ax = plt.subplots(
        figsize=(18, max(8, len(names) * 0.35))
    )

    Phylo.draw(
        tree,
        axes=ax,
        do_show=False
    )

    ax.set_title(
        f"{representation.upper()} | {dataset}\n"
        f"{metric.upper()} + {algorithm.upper()}",
        fontsize=14
    )

    ax.set_xlabel("Branch length")

    plt.tight_layout()

    plt.savefig(
        folder / "phylogenetic_tree.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"COMPLETED: {folder}")


# MAIN ANALYSIS

def run_analysis():

    print("\nFINAL PHYLOGENETIC ANALYSIS")
    print("=" * 50)

    matrix_count = 0
    tree_count = 0

    configurations = [
        ("cgr", CGR_K),
        ("fcgr", FCGR_K)
    ]

    for representation, k in configurations:

        for dataset in DATASETS:

            print(f"\nProcessing: {representation} | {dataset}")

            names, features = process_dataset(
                dataset, k, representation
            )

            if names is None:
                print("WARNING: Not enough valid FASTA files")
                continue

            for metric in ["cosine", "jaccard"]:

                distances = calculate_distance_matrix(
                    features, metric
                )

                metric_folder = (
                    OUTPUT_DIR
                    / representation
                    / dataset
                    / metric
                )

                save_distance_matrix(
                    metric_folder,
                    names,
                    distances
                )

                matrix_count += 1

                for algorithm in ["upgma", "nj"]:

                    tree = construct_tree(
                        names,
                        distances,
                        algorithm
                    )

                    save_tree(
                        metric_folder / algorithm,
                        tree,
                        names,
                        representation,
                        dataset,
                        metric,
                        algorithm
                    )

                    tree_count += 1

    print("\n" + "=" * 50)
    print("PHYLOGENETIC ANALYSIS COMPLETED")
    print("Distance matrices:", matrix_count)
    print("Phylogenetic trees:", tree_count)
    print("Newick files:", tree_count)
    print("Output location:", OUTPUT_DIR)


if __name__ == "__main__":
    run_analysis()


