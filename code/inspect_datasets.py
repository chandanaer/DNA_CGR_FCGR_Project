
from pathlib import Path
from Bio import SeqIO

BASE_DIR = Path(__file__).resolve().parent.parent

DATASETS = [
    "ecoli_shigella",
    "fish_mito",
    "mammal_mito",
    "yersinia"
]

EXTENSIONS = {".fasta", ".fa", ".fna", ".fas"}

for dataset in DATASETS:
    folder = BASE_DIR / "datasets" / dataset

    print("\n" + "=" * 65)
    print("DATASET:", dataset)

    files = sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )

    total = 0

    for file in files:
        records = list(SeqIO.parse(str(file), "fasta"))
        total += len(records)

        for record in records:
            print(
                f"{file.name} | "
                f"{record.description} | "
                f"Length: {len(record.seq)}"
            )

    print("FASTA files:", len(files))
    print("Total sequences:", total)

print("\nDATASET INSPECTION COMPLETED")
