
from Bio import SeqIO
import matplotlib.pyplot as plt
import numpy as np
import os

# ============================================================
# CONFIGURATION
# ============================================================

DATASETS = {
    "yersinia": "datasets/yersinia",
    "fish_mito": "datasets/fish_mito",
    "mammal_mito": "datasets/mammal_mito",
    "ecoli_shigella": "datasets/ecoli_shigella"
}

OUTPUT_DIR = "output/cgr_grayscale"

K_VALUES = {
    "fish_mito": [6],
    "mammal_mito": [6],
    "ecoli_shigella": [11],
    "yersinia": [11]
}

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# CHAOS GAME REPRESENTATION (CGR)
# ============================================================

def generate_cgr(sequence):
    """Generate CGR coordinates from a DNA sequence."""

    corners = {
        "A": (-1, -1),
        "C": (-1, 1),
        "G": (1, 1),
        "T": (1, -1)
    }

    x = 0.0
    y = 0.0
    x_coords = []
    y_coords = []

    for base in sequence.upper():
        if base not in corners:
            continue

        corner_x, corner_y = corners[base]

        x = (x + corner_x) / 2
        y = (y + corner_y) / 2

        x_coords.append(x)
        y_coords.append(y)

    return x_coords, y_coords


# ============================================================
# GENERATE A GRAYSCALE CGR IMAGE
# ============================================================

def save_cgr_image(sequence, dataset_name, record_id, k):
    """
    Convert CGR coordinates into a k-mer frequency image.
    Each pixel represents a k-mer frequency.
    """

    x_coords, y_coords = generate_cgr(sequence)

    if not x_coords:
        print("No valid DNA bases:", record_id)
        return False

    size = 2 ** k
    matrix = np.zeros((size, size), dtype=np.uint32)

    # Map CGR coordinates to image pixels
    for x, y in zip(x_coords, y_coords):
        col = min(size - 1, max(0, int((x + 1) / 2 * size)))
        row = min(size - 1, max(0, int((y + 1) / 2 * size)))

        # Flip the row so the vertical orientation is consistent
        row = size - 1 - row
        matrix[row, col] += 1

    # Log scaling makes differences in frequency easier to see
    image_data = np.log1p(matrix)

    fig, ax = plt.subplots(figsize=(8, 8))

    image = ax.imshow(
        image_data,
        cmap="gray",
        origin="upper",
        interpolation="nearest",
        aspect="equal"
    )

    ax.set_title(
        f"Grayscale CGR - {dataset_name} - {record_id} (k={k})"
    )
    ax.set_xlabel("CGR X")
    ax.set_ylabel("CGR Y")

    fig.colorbar(image, ax=ax, label="log(1 + k-mer frequency)")

    # Use a separate output directory for each dataset
    dataset_output_dir = os.path.join(OUTPUT_DIR, dataset_name)
    os.makedirs(dataset_output_dir, exist_ok=True)

    output_file = os.path.join(
        dataset_output_dir,
        f"{record_id}_CGR_k{k}_grayscale.png"
    )

    fig.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print("Saved:", output_file)
    return True


# ============================================================
# PROCESS ALL FASTA FILES
# ============================================================

total_sequences = 0
total_images = 0

for dataset_name, dataset_path in DATASETS.items():

    if not os.path.isdir(dataset_path):
        print("Dataset folder not found:", dataset_path)
        continue

    print(f"\nProcessing dataset: {dataset_name}")

    for filename in sorted(os.listdir(dataset_path)):

        if not filename.lower().endswith(
            (".fasta", ".fa", ".fna", ".fas")
        ):
            continue

        file_path = os.path.join(dataset_path, filename)

        try:
            for record in SeqIO.parse(file_path, "fasta"):

                sequence = str(record.seq).upper()

                if not sequence:
                    print("Skipping empty sequence:", record.id)
                    continue

                total_sequences += 1

                for k in K_VALUES[dataset_name]:
                    success = save_cgr_image(
                        sequence,
                        dataset_name,
                        record.id,
                        k
                    )

                    if success:
                        total_images += 1

        except Exception as error:
            print(f"Error processing {filename}: {error}")


# ============================================================
# COMPLETION MESSAGE
# ============================================================

print("\n" + "=" * 60)
print("GRAYSCALE CGR GENERATION COMPLETED")
print("Sequences processed:", total_sequences)
print("Images generated:", total_images)
print("Output folder:", OUTPUT_DIR)
print("=" * 60)
