from Bio import SeqIO
import numpy as np
import matplotlib.pyplot as plt
import os


# ============================================================
# FCGR FUNCTION
# ============================================================

def generate_fcgr(sequence, k):

    size = 2 ** k

    matrix = np.zeros(
        (size, size),
        dtype=np.int64
    )

    # Coordinates of DNA bases
    # A = bottom-left
    # C = top-left
    # G = top-right
    # T = bottom-right

    corners = {
        "A": (0, 0),
        "C": (0, 1),
        "G": (1, 1),
        "T": (1, 0)
    }

    total_kmers = len(sequence) - k + 1

    for i in range(total_kmers):

        kmer = sequence[i:i + k]

        # Ignore k-mers containing N or other invalid bases
        if any(base not in corners for base in kmer):
            continue

        # Start at center
        x = 0.5
        y = 0.5

        # Calculate CGR coordinate of the k-mer
        for base in kmer:

            corner_x, corner_y = corners[base]

            x = (x + corner_x) / 2
            y = (y + corner_y) / 2

        # Convert normalized coordinates to matrix coordinates
        col = int(x * size)
        row = int(y * size)

        # Prevent boundary overflow
        col = min(col, size - 1)
        row = min(row, size - 1)

        matrix[row, col] += 1

    return matrix


# ============================================================
# READ DNA SEQUENCE
# ============================================================

file_path = "datasets/yersinia/AAKT020000.fasta"

record = SeqIO.read(
    file_path,
    "fasta"
)

sequence = str(record.seq).upper()

print("=" * 60)
print("CORRECTED FREQUENCY CHAOS GAME REPRESENTATION")
print("=" * 60)

print("Sequence ID:", record.id)
print("Sequence length:", len(sequence))


# ============================================================
# OUTPUT FOLDER
# ============================================================

os.makedirs(
    "output/fcgr",
    exist_ok=True
)


# ============================================================
# GENERATE FCGR
# ============================================================

for k in [2, 3, 4]:

    print("\nGenerating FCGR for k =", k)

    matrix = generate_fcgr(
        sequence,
        k
    )

    # Log transformation for visualization
    image = np.log1p(matrix)

    plt.figure(
        figsize=(8, 8)
    )

    plt.imshow(
        image,
        interpolation="nearest",
        origin="lower"
    )

    plt.title(
        f"Frequency Chaos Game Representation (FCGR)\n"
        f"{record.id} - k={k}"
    )

    plt.xlabel("FCGR X")
    plt.ylabel("FCGR Y")

    plt.colorbar(
        label="log(1 + frequency)"
    )

    output_file = (
        f"output/fcgr/"
        f"{record.id}_FCGR_k{k}.png"
    )

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        "Saved:",
        output_file
    )


print("\n" + "=" * 60)
print("CORRECTED FCGR GENERATION COMPLETED")
print("=" * 60)