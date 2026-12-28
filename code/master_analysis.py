from Bio import SeqIO
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# PROJECT SETTINGS
# ============================================================

DATASETS = {
    "yersinia": "datasets/yersinia",
    "fish_mito": "datasets/fish_mito",
    "mammal_mito": "datasets/mammal_mito",
    "ecoli_shigella": "datasets/ecoli_shigella"
}

K_VALUES = [2, 3, 4]


# ============================================================
# OUTPUT FOLDERS
# ============================================================

os.makedirs("output/cgr", exist_ok=True)
os.makedirs("output/fcgr", exist_ok=True)
os.makedirs("output/results", exist_ok=True)


# ============================================================
# READ FASTA FILE
# ============================================================

def read_fasta_file(file_path):

    sequences = []

    for record in SeqIO.parse(file_path, "fasta"):

        sequence = str(record.seq).upper()

        # Keep only A, C, G, T
        sequence = "".join(
            base for base in sequence
            if base in "ACGT"
        )

        if sequence:
            sequences.append(sequence)

    return "".join(sequences)


# ============================================================
# BASIC DNA ANALYSIS
# ============================================================

def analyze_sequence(sequence):

    length = len(sequence)

    A = sequence.count("A")
    C = sequence.count("C")
    G = sequence.count("G")
    T = sequence.count("T")

    if length > 0:
        gc = ((G + C) / length) * 100
        at = ((A + T) / length) * 100
    else:
        gc = 0
        at = 0

    return length, A, C, G, T, gc, at


# ============================================================
# CGR
# ============================================================

def generate_cgr(sequence, dataset_name, file_name):

    corners = {
        "A": (-1, -1),
        "C": (-1, 1),
        "G": (1, 1),
        "T": (1, -1)
    }

    x = 0
    y = 0

    x_points = []
    y_points = []

    for base in sequence:

        corner_x, corner_y = corners[base]

        x = (x + corner_x) / 2
        y = (y + corner_y) / 2

        x_points.append(x)
        y_points.append(y)

    plt.figure(figsize=(8, 8))

    plt.scatter(
        x_points,
        y_points,
        s=0.1,
        alpha=0.5
    )

    plt.text(-1, -1, "A", fontsize=15)
    plt.text(-1, 1, "C", fontsize=15)
    plt.text(1, 1, "G", fontsize=15)
    plt.text(1, -1, "T", fontsize=15)

    plt.title(
        f"CGR - {dataset_name}\n{file_name}"
    )

    plt.xlabel("X")
    plt.ylabel("Y")

    plt.xlim(-1.05, 1.05)
    plt.ylim(-1.05, 1.05)

    plt.grid(True)

    safe_name = os.path.splitext(file_name)[0]

    output_file = (
        f"output/cgr/"
        f"{dataset_name}_{safe_name}_CGR.png"
    )

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    return output_file


# ============================================================
# FCGR
# ============================================================

def generate_fcgr(sequence, k):

    size = 2 ** k

    matrix = np.zeros(
        (size, size),
        dtype=np.int64
    )

    # DNA base coordinates
    corners = {
        "A": (0, 0),
        "C": (0, 1),
        "G": (1, 1),
        "T": (1, 0)
    }

    total_kmers = len(sequence) - k + 1

    for i in range(total_kmers):

        kmer = sequence[i:i + k]

        # Ignore invalid DNA bases
        if any(base not in corners for base in kmer):
            continue

        # Start from center
        x = 0.5
        y = 0.5

        # Calculate CGR position for the k-mer
        for base in kmer:

            corner_x, corner_y = corners[base]

            x = (x + corner_x) / 2
            y = (y + corner_y) / 2

        # Convert to matrix coordinates
        col = int(x * size)
        row = int(y * size)

        # Prevent index overflow
        col = min(col, size - 1)
        row = min(row, size - 1)

        matrix[row, col] += 1

    return matrix

# ============================================================
# PROCESS ONE FILE
# ============================================================

def process_file(dataset_name, file_path):

    file_name = os.path.basename(file_path)

    print("\n" + "=" * 70)
    print("Processing:", dataset_name, "/", file_name)
    print("=" * 70)

    sequence = read_fasta_file(file_path)

    if not sequence:
        print("No valid DNA sequence found.")
        return None

    length, A, C, G, T, gc, at = analyze_sequence(sequence)

    print("Sequence length:", length)
    print("A:", A)
    print("C:", C)
    print("G:", G)
    print("T:", T)
    print("GC%:", round(gc, 2))
    print("AT%:", round(at, 2))

    # ----------------------------
    # CGR
    # ----------------------------

    cgr_file = generate_cgr(
        sequence,
        dataset_name,
        file_name
    )

    print("CGR saved:", cgr_file)

    # ----------------------------
    # FCGR
    # ----------------------------

    safe_name = os.path.splitext(file_name)[0]

    for k in K_VALUES:

        matrix = generate_fcgr(
            sequence,
            k
        )

        image = np.log1p(matrix)

        plt.figure(figsize=(8, 8))

        plt.imshow(
            image,
            interpolation="nearest"
        )

        plt.title(
            f"FCGR - {dataset_name}\n"
            f"{file_name} - k={k}"
        )

        plt.xlabel("FCGR X")
        plt.ylabel("FCGR Y")

        plt.colorbar(
            label="log(1 + frequency)"
        )

        output_file = (
            f"output/fcgr/"
            f"{dataset_name}_{safe_name}_FCGR_k{k}.png"
        )

        plt.savefig(
            output_file,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print(
            f"FCGR k={k} saved:",
            output_file
        )

    return {
        "Dataset": dataset_name,
        "File": file_name,
        "Length": length,
        "A": A,
        "C": C,
        "G": G,
        "T": T,
        "GC_%": round(gc, 2),
        "AT_%": round(at, 2)
    }


# ============================================================
# MAIN PROGRAM
# ============================================================

all_results = []

for dataset_name, folder in DATASETS.items():

    print("\n\n")
    print("#" * 70)
    print("DATASET:", dataset_name.upper())
    print("#" * 70)

    if not os.path.exists(folder):

        print(
            "Folder not found:",
            folder
        )

        continue

    files = sorted(
        os.listdir(folder)
    )

    fasta_files = [
        f for f in files
        if f.lower().endswith(
            (".fasta", ".fa", ".fna")
        )
    ]

    print(
        "FASTA files found:",
        len(fasta_files)
    )

    for filename in fasta_files:

        file_path = os.path.join(
            folder,
            filename
        )

        result = process_file(
            dataset_name,
            file_path
        )

        if result:
            all_results.append(result)


# ============================================================
# SAVE FINAL RESULTS
# ============================================================

if all_results:

    df = pd.DataFrame(
        all_results
    )

    output_file = (
        "output/results/"
        "all_datasets_analysis.csv"
    )

    df.to_csv(
        output_file,
        index=False
    )

    print("\n\n")
    print("=" * 70)
    print("COMPLETE PROJECT ANALYSIS FINISHED")
    print("=" * 70)

    print("\nTotal files processed:", len(df))

    print("\nDataset summary:")

    print(
        df.groupby("Dataset")
        .size()
        .to_string()
    )

    print(
        "\nFinal results saved to:"
    )

    print(output_file)

else:

    print(
        "No FASTA files were found."
    )