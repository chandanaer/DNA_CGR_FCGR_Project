
from Bio import SeqIO
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import re

# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASETS = {
    "yersinia": BASE_DIR / "datasets" / "yersinia",
    "fish_mito": BASE_DIR / "datasets" / "fish_mito",
    "mammal_mito": BASE_DIR / "datasets" / "mammal_mito",
    "ecoli_shigella": BASE_DIR / "datasets" / "ecoli_shigella",
}

OUTPUT_DIR = BASE_DIR / "output" / "fcgr_grayscale"
K_VALUES = {
    "fish_mito": [6],
    "mammal_mito": [6],
    "ecoli_shigella": [11],
    "yersinia": [11]
}

FASTA_EXTENSIONS = {".fasta", ".fa", ".fna", ".fas"}


# ==========================================
# GENERATE FCGR MATRIX
# ==========================================

def generate_fcgr(sequence, k):
    size = 2 ** k
    matrix = np.zeros((size, size), dtype=np.int64)

    sequence = str(sequence).upper()
    valid_bases = set("ACGT")

    # A: bottom-left, C: top-left,
    # G: top-right, T: bottom-right
    for start in range(len(sequence) - k + 1):
        kmer = sequence[start:start + k]

        if any(base not in valid_bases for base in kmer):
            continue

        x = 0
        y = 0

        for base in kmer:
            x = x * 2 + (1 if base in "GT" else 0)
            y = y * 2 + (1 if base in "CG" else 0)

        matrix[y, x] += 1

    return matrix


# ==========================================
# SAVE GRAYSCALE FCGR IMAGE
# ==========================================

def save_fcgr_image(sequence, dataset, record_id, k):
    matrix = generate_fcgr(sequence, k)

    if matrix.sum() == 0:
        print(f"Skipped: {dataset}/{record_id}, k={k}")
        return False

    output_folder = OUTPUT_DIR / dataset
    output_folder.mkdir(parents=True, exist_ok=True)

    safe_id = re.sub(r"[^A-Za-z0-9_.-]", "_", record_id)
    output_file = output_folder / (
        f"{safe_id}_FCGR_k{k}_grayscale.png"
    )

    # Log scaling improves visibility of less frequent k-mers.
    image_matrix = np.log1p(matrix)

    plt.figure(figsize=(8, 8))
    plt.imshow(
        image_matrix,
        cmap="gray",
        origin="lower",
        interpolation="nearest"
    )

    plt.title(f"Grayscale FCGR - {dataset} - {record_id} (k={k})")
    plt.xlabel("FCGR X")
    plt.ylabel("FCGR Y")
    plt.colorbar(label="log(1 + k-mer frequency)")
    plt.tight_layout()

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    print(f"Saved: {output_file.relative_to(BASE_DIR)}")
    return True


# ==========================================
# MAIN PROGRAM
# ==========================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total_sequences = 0
    total_images = 0

    print("=" * 60)
    print("GRAYSCALE FCGR GENERATION")
    print("=" * 60)

    for dataset, dataset_path in DATASETS.items():
        print(f"\nProcessing dataset: {dataset}")

        if not dataset_path.exists():
            print(f"Dataset folder not found: {dataset_path}")
            continue

        fasta_files = sorted(
            file for file in dataset_path.rglob("*")
            if file.is_file()
            and file.suffix.lower() in FASTA_EXTENSIONS
        )

        if not fasta_files:
            print("No FASTA files found in this dataset.")
            continue

        for fasta_file in fasta_files:
            try:
                for record in SeqIO.parse(str(fasta_file), "fasta"):
                    sequence = str(record.seq)

                    if not sequence:
                        continue

                    total_sequences += 1

                    for k in K_VALUES[dataset]:
                         success = save_fcgr_image(
                            sequence,
                            dataset,
                            record.id,
                            k
                        )

                    if success:
                        total_images += 1

            except Exception as error:
                print(f"Error reading {fasta_file.name}: {error}")

    print("\n" + "=" * 60)
    print("GRAYSCALE FCGR GENERATION COMPLETED")
    print(f"Sequences processed: {total_sequences}")
    print(f"Images saved: {total_images}")
    print(f"Output folder: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
