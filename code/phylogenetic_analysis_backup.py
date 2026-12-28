
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from Bio import SeqIO, Phylo
from Bio.Phylo.TreeConstruction import DistanceMatrix, DistanceTreeConstructor
from scipy.spatial.distance import pdist, squareform


# ==========================================================
# PROJECT PATHS
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "datasets"
OUTPUT_DIR = BASE_DIR / "output" / "phylogenetic_trees"

DATASETS = [
    "ecoli_shigella",
    "fish_mito",
    "mammal_mito",
    "yersinia"
]

# Representation parameters
CGR_K = 6
FCGR_K = 4

BASE_MAP = np.full(256, 255, dtype=np.uint8)
BASE_MAP[ord("A")] = 0
BASE_MAP[ord("C")] = 1
BASE_MAP[ord("G")] = 2
BASE_MAP[ord("T")] = 3


# ==========================================================
# DNA K-MER FEATURE EXTRACTION
# ==========================================================

def extract_kmer_features(sequence, k):

    sequence = sequence.upper().encode("ascii", errors="ignore")

    if len(sequence) < k:
        return np.zeros(4 ** k, dtype=np.float64)

    bases = np.frombuffer(sequence, dtype=np.uint8)
    encoded = BASE_MAP[bases]

    total = len(encoded) - k + 1

    codes = np.zeros(total, dtype=np.uint32)
    valid = np.ones(total, dtype=bool)

    for i in range(k):

        values = encoded[i:i + total]
        valid &= values < 4

        codes = codes * 4 + np.where(
            values < 4, values, 0
        ).astype(np.uint32)

    counts = np.bincount(
        codes[valid],
        minlength=4 ** k
    ).astype(np.float64)

    return counts


# ==========================================================
# READ ONE FASTA FILE
# ==========================================================

def process_fasta_file(filepath, k):

    total_features = np.zeros(
        4 ** k,
        dtype=np.float64
    )

    records_found = 0

    for record in SeqIO.parse(str(filepath), "fasta"):

        sequence = str(record.seq)

        if not sequence:
            continue

        features = extract_kmer_features(sequence, k)

        total_features += features
        records_found += 1

    if records_found == 0 or total_features.sum() == 0:
        return None

    # Normalize feature frequencies
    total_features /= total_features.sum()

    return total_features


# ==========================================================
# PROCESS COMPLETE DATASET
# ==========================================================

def process_dataset(dataset_name, k, representation):

    folder = DATASET_DIR / dataset_name

    if not folder.exists():
        print(f"Dataset folder not found: {folder}")
        return None, None

    fasta_files = sorted([
        p for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in (
            ".fasta", ".fa", ".fna", ".fas"
        )
    ])

    names = []
    feature_vectors = []

    print(f"\nProcessing {dataset_name} - {representation}")

    for filepath in fasta_files:

        print(f"Reading: {filepath.name}")

        features = process_fasta_file(filepath, k)

        if features is None:
            print(f"WARNING: Skipping {filepath.name}")
            continue

        names.append(filepath.stem)
        feature_vectors.append(features)

    if len(names) < 2:
        print("Not enough valid sequences for tree generation.")
        return None, None

    # Ensure unique labels
    unique_names = []
    seen = {}

    for name in names:
        count = seen.get(name, 0)
        seen[name] = count + 1

        if count:
            unique_names.append(f"{name}_{count}")
        else:
            unique_names.append(name)

    matrix = np.array(feature_vectors)

    print(f"Valid FASTA files: {len(names)}")
    print(f"Feature dimensions: {matrix.shape[1]}")

    return unique_names, matrix


# ==========================================================
# GENERATE DISTANCE MATRIX
# ==========================================================

def calculate_distance_matrix(feature_matrix):

    distances = squareform(
        pdist(feature_matrix, metric="cosine")
    )

    # Protect against floating-point errors
    distances = np.nan_to_num(
        distances,
        nan=0.0,
        posinf=1.0,
        neginf=0.0
    )

    distances = np.clip(distances, 0.0, 1.0)

    return distances


# ==========================================================
# CONSTRUCT NEIGHBOR-JOINING TREE
# ==========================================================

def construct_phylogenetic_tree(names, distances):

    lower_triangle = []

    for i in range(len(names)):

        row = [
            float(distances[i, j])
            for j in range(i + 1)
        ]

        lower_triangle.append(row)

    distance_matrix = DistanceMatrix(
        names=names,
        matrix=lower_triangle
    )

    constructor = DistanceTreeConstructor()

    tree = constructor.nj(distance_matrix)

    tree.rooted = False

    return tree


# ==========================================================
# SAVE RESULTS
# ==========================================================

def save_results(
    dataset_name,
    representation,
    names,
    feature_matrix,
    distances,
    tree
):

    output_folder = OUTPUT_DIR / representation / dataset_name

    output_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save distance matrix
    distance_df = pd.DataFrame(
        distances,
        index=names,
        columns=names
    )

    distance_df.to_csv(
        output_folder / "distance_matrix.csv"
    )

    # Save feature vectors
    feature_df = pd.DataFrame(
        feature_matrix,
        index=names
    )

    feature_df.index.name = "Sequence"

    feature_df.to_csv(
        output_folder / "feature_vectors.csv"
    )

    # Save Newick tree
    Phylo.write(
        tree,
        str(output_folder / "phylogenetic_tree.nwk"),
        "newick"
    )

    # Save tree image
    fig, ax = plt.subplots(
        figsize=(15, max(8, len(names) * 0.35))
    )

    Phylo.draw(
        tree,
        axes=ax,
        do_show=False
    )

    ax.set_title(
        f"{representation.upper()} Phylogenetic Tree\n"
        f"{dataset_name}",
        fontsize=14
    )

    plt.tight_layout()

    plt.savefig(
        output_folder / "phylogenetic_tree.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved results: {output_folder}")


# ==========================================================
# MAIN ANALYSIS
# ==========================================================

def run_analysis():

    print("\n======================================")
    print(" DNA CGR AND FCGR PHYLOGENETIC ANALYSIS")
    print("======================================")

    configurations = [
        ("cgr", CGR_K),
        ("fcgr", FCGR_K)
    ]

    for representation, k in configurations:

        print(f"\n\n========== {representation.upper()} ==========")

        for dataset_name in DATASETS:

            names, features = process_dataset(
                dataset_name,
                k,
                representation
            )

            if names is None:
                continue

            distances = calculate_distance_matrix(features)

            tree = construct_phylogenetic_tree(
                names,
                distances
            )

            save_results(
                dataset_name,
                representation,
                names,
                features,
                distances,
                tree
            )

    print("\n======================================")
    print(" PHYLOGENETIC ANALYSIS COMPLETED")
    print("======================================")

    print(f"\nOutput location: {OUTPUT_DIR}")


# ==========================================================
# PROGRAM ENTRY POINT
# ==========================================================

if __name__ == "__main__":
    run_analysis()
