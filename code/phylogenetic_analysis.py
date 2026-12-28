
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import squareform
from Bio import SeqIO, Phylo
from Bio.Phylo.TreeConstruction import DistanceMatrix, DistanceTreeConstructor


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
K_VALUES = {
    "ecoli_shigella": 11,
    "fish_mito": 6,
    "mammal_mito": 6,
    "yersinia": 11
}

BASE_MAP = np.full(256, 255, dtype=np.uint8)
BASE_MAP[ord("A")] = 0
BASE_MAP[ord("C")] = 1
BASE_MAP[ord("G")] = 2
BASE_MAP[ord("T")] = 3



# ==========================================================
# CGR FEATURE EXTRACTION
# ==========================================================
def extract_cgr_features(sequence, k):
    size = 2 ** k
    occupied = np.zeros(size * size, dtype=np.uint8)

    corners = {
        "A": (-1, -1),
        "C": (-1, 1),
        "G": (1, 1),
        "T": (1, -1)
    }

    x = 0.0
    y = 0.0

    for base in sequence.upper():
        if base not in corners:
            continue

        corner_x, corner_y = corners[base]

        x = (x + corner_x) / 2
        y = (y + corner_y) / 2

        col = min(size - 1, max(0, int((x + 1) / 2 * size)))
        row = min(size - 1, max(0, int((y + 1) / 2 * size)))

        row = size - 1 - row

        occupied[row * size + col] = 1

    return np.packbits(occupied)


def extract_fcgr_features(sequence, k):
    size = 2 ** k
    occupied = np.zeros(size * size, dtype=np.uint8)

    sequence = sequence.upper()
    valid_bases = set("ACGT")

    for start in range(len(sequence) - k + 1):
        kmer = sequence[start:start + k]

        if any(base not in valid_bases for base in kmer):
            continue

        x = 0
        y = 0

        for base in kmer:
            x = x * 2 + (1 if base in "GT" else 0)
            y = y * 2 + (1 if base in "CG" else 0)

        occupied[y * size + x] = 1

    return np.packbits(occupied)




# ==========================================================
# FCGR FEATURE EXTRACTION
# ==========================================================


def extract_fcgr_features(sequence, k):
    size = 2 ** k
    occupied = np.zeros(size * size, dtype=np.bool_)

    sequence = sequence.upper()
    valid_bases = set("ACGT")

    for start in range(len(sequence) - k + 1):
        kmer = sequence[start:start + k]

        if any(base not in valid_bases for base in kmer):
            continue

        x = y = 0

        for base in kmer:
            x = x * 2 + (1 if base in "GT" else 0)
            y = y * 2 + (1 if base in "CG" else 0)

        occupied[y * size + x] = True

    return np.packbits(occupied)



# ==========================================================
# READ ONE FASTA FILE
# ==========================================================


def process_fasta_file(filepath, k, representation):

    combined_features = None
    records_found = 0

    for record in SeqIO.parse(str(filepath), "fasta"):

        sequence = str(record.seq).upper()

        if not sequence:
            continue

        if representation == "cgr":
            features = extract_cgr_features(sequence, k)

        elif representation == "fcgr":
            features = extract_fcgr_features(sequence, k)

        else:
            raise ValueError(
                f"Unknown representation: {representation}"
            )

        if combined_features is None:
            combined_features = features.copy()
        else:
            np.bitwise_or(
                combined_features,
                features,
                out=combined_features
            )

        records_found += 1

    if records_found == 0:
        return None

    return combined_features



# ==========================================================
# PROCESS COMPLETE DATASET
# ==========================================================


def process_dataset(dataset_name, representation):

    folder = DATASET_DIR / dataset_name

    if not folder.exists():
        print(f"Dataset folder not found: {folder}")
        return None, None

    k = K_VALUES[dataset_name]

    fasta_files = sorted([
        p for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in (
            ".fasta", ".fa", ".fna", ".fas"
        )
    ])

    names = []
    feature_vectors = []

    print(f"\nProcessing {dataset_name} - {representation.upper()}")
    print(f"Using k-value: {k}")

    for filepath in fasta_files:

        print(f"Reading: {filepath.name}")

        features = process_fasta_file(
            filepath,
            k,
            representation
        )

        if features is None:
            print(f"WARNING: Skipping {filepath.name}")
            continue

        names.append(filepath.stem)
        feature_vectors.append(features)

    if len(names) < 2:
        print("Not enough valid sequences for tree generation.")
        return None, None

    unique_names = []
    seen = {}

    for name in names:

        count = seen.get(name, 0)
        seen[name] = count + 1

        if count:
            unique_names.append(f"{name}_{count}")
        else:
            unique_names.append(name)

    # IMPORTANT: These lines must be outside the for loop
    matrix = np.stack(feature_vectors)

    print(f"Valid FASTA files: {len(names)}")
    print(f"Packed feature dimensions: {matrix.shape[1]}")

    return unique_names, matrix




# ==========================================================
# GENERATE DISTANCE MATRIX
# ==========================================================


def calculate_distance_matrix(feature_matrix):
    n = len(feature_matrix)
    distance_matrix = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        for j in range(i + 1, n):
            intersection = np.unpackbits(
                np.bitwise_and(feature_matrix[i], feature_matrix[j])
            ).sum()

            union = np.unpackbits(
                np.bitwise_or(feature_matrix[i], feature_matrix[j])
            ).sum()

            if union == 0:
                distance = 0.0
            else:
                distance = 1.0 - (intersection / union)

            distance_matrix[i, j] = distance
            distance_matrix[j, i] = distance

    return distance_matrix

# ==========================================================
# CONSTRUCT NEIGHBOR-JOINING TREE
# ==========================================================

def construct_phylogenetic_tree(distance_matrix, names):

    from scipy.cluster.hierarchy import linkage, to_tree
    from Bio import Phylo
    from io import StringIO

    # Convert square distance matrix to condensed format
    condensed = squareform(distance_matrix, checks=False)

    # Perform UPGMA clustering (average linkage)
    Z = linkage(condensed, method="average")

    # Convert SciPy clustering result into Newick format
    root = to_tree(Z)

    def build_newick(node, parent_distance=0.0):
        if node.is_leaf():
            label = names[node.id]
            branch_length = parent_distance - node.dist
            return f"'{label}':{max(0.0, branch_length):.8f}"

        left = build_newick(node.left, node.dist)
        right = build_newick(node.right, node.dist)

        branch_length = parent_distance - node.dist

        return (
            f"({left},{right}):"
            f"{max(0.0, branch_length):.8f}"
        )

    newick = build_newick(root) + ";"

    tree = Phylo.read(StringIO(newick), "newick")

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
    output_folder.mkdir(parents=True, exist_ok=True)

    # 1. Save Jaccard distance matrix
    distance_df = pd.DataFrame(
        distances,
        index=names,
        columns=names
    )
    distance_df.to_csv(output_folder / "distance_matrix.csv")

    # 2. Save feature summary instead of huge packed vectors
    feature_summary = []

    for name, features in zip(names, feature_matrix):
        occupied_cells = int(np.unpackbits(features).sum())

        feature_summary.append({
            "Sequence": name,
            "Occupied_Cells": occupied_cells
        })

    feature_df = pd.DataFrame(feature_summary)
    feature_df.to_csv(
        output_folder / "feature_summary.csv",
        index=False
    )

    # 3. Save UPGMA tree in Newick format
    Phylo.write(
        tree,
        str(output_folder / "phylogenetic_tree.nwk"),
        "newick"
    )

    
    # 4. Save improved phylogenetic tree image
    fig, ax = plt.subplots(
        figsize=(18, max(10, len(names) * 0.4))
    )

    # Draw tree without internal node labels
    Phylo.draw(
        tree,
        axes=ax,
        do_show=False,
        label_func=lambda clade: (
            clade.name if clade.is_terminal() else None
        )
    )

    ax.set_title(
        f"{representation.upper()} Phylogenetic Tree - {dataset_name}",
        fontsize=16,
        fontweight="bold",
        pad=20
    )

    ax.set_xlabel(
        "Jaccard evolutionary distance",
        fontsize=12,
        labelpad=10
    )

    ax.set_ylabel("Organisms", fontsize=12)

    ax.tick_params(axis="both", labelsize=10)

    # Remove unnecessary top and right borders
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()

    plt.savefig(
        output_folder / "phylogenetic_tree.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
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

    configurations = ["cgr", "fcgr"]

    for representation in configurations:

        print(f"\n\n========== {representation.upper()} ==========")

        for dataset_name in DATASETS:

            print(f"\nProcessing dataset: {dataset_name}")

            names, features = process_dataset(
                dataset_name,
                representation
            )

            if names is None or len(names) < 2:
                print("Skipping dataset: insufficient sequences.")
                continue

            distances = calculate_distance_matrix(features)

            tree = construct_phylogenetic_tree(
                distances,
                names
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
