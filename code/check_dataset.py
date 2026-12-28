from Bio import SeqIO
import os
import pandas as pd

# Folder containing Yersinia FASTA files
dataset_folder = "datasets/yersinia"

results = []

# Read every FASTA file
for filename in os.listdir(dataset_folder):

    if filename.lower().endswith((".fasta", ".fa", ".fna")):

        file_path = os.path.join(dataset_folder, filename)

        # Read FASTA
        record = SeqIO.read(file_path, "fasta")

        sequence = str(record.seq).upper()

        # Remove invalid characters for basic DNA statistics
        valid_sequence = "".join(
            base for base in sequence
            if base in "ACGT"
        )

        length = len(valid_sequence)

        # Count bases
        A = valid_sequence.count("A")
        C = valid_sequence.count("C")
        G = valid_sequence.count("G")
        T = valid_sequence.count("T")

        # GC percentage
        if length > 0:
            gc_percentage = ((G + C) / length) * 100
            at_percentage = ((A + T) / length) * 100
        else:
            gc_percentage = 0
            at_percentage = 0

        results.append({
            "File": filename,
            "Sequence_ID": record.id,
            "Length": length,
            "A": A,
            "C": C,
            "G": G,
            "T": T,
            "GC_%": round(gc_percentage, 2),
            "AT_%": round(at_percentage, 2)
        })


# Create DataFrame
df = pd.DataFrame(results)

# Display results
print("\n" + "=" * 80)
print("YERSINIA DNA DATASET ANALYSIS")
print("=" * 80)

print(df.to_string(index=False))

# Create results folder if it doesn't exist
os.makedirs("output/results", exist_ok=True)

# Save results
output_file = "output/results/yersinia_analysis.csv"

df.to_csv(output_file, index=False)

print("\n" + "=" * 80)
print("Analysis completed successfully!")
print("Results saved to:", output_file)
print("=" * 80)