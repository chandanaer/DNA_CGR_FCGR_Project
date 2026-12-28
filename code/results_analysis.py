import pandas as pd
import matplotlib.pyplot as plt
import os

# ============================================================
# LOAD FINAL RESULTS
# ============================================================

input_file = "output/results/all_datasets_analysis.csv"

df = pd.read_csv(input_file)

print("=" * 70)
print("DNA DATASET COMPARISON ANALYSIS")
print("=" * 70)

print("\nTotal files:", len(df))

print("\nFiles per dataset:")
print(df["Dataset"].value_counts())


# ============================================================
# DATASET SUMMARY
# ============================================================

summary = df.groupby("Dataset").agg(
    Files=("File", "count"),
    Average_Length=("Length", "mean"),
    Minimum_Length=("Length", "min"),
    Maximum_Length=("Length", "max"),
    Average_GC=("GC_%", "mean"),
    Average_AT=("AT_%", "mean")
).round(2)

print("\n" + "=" * 70)
print("DATASET SUMMARY")
print("=" * 70)

print(summary)


# ============================================================
# SAVE SUMMARY
# ============================================================

os.makedirs("output/results", exist_ok=True)

summary_file = "output/results/dataset_summary.csv"

summary.to_csv(summary_file)

print("\nSummary saved to:")
print(summary_file)


# ============================================================
# GRAPH 1 — AVERAGE GC CONTENT
# ============================================================

plt.figure(figsize=(9, 6))

plt.bar(
    summary.index,
    summary["Average_GC"]
)

plt.title("Average GC Content by Dataset")
plt.xlabel("Dataset")
plt.ylabel("Average GC Content (%)")

plt.xticks(rotation=20)

plt.tight_layout()

gc_file = "output/results/average_gc_content.png"

plt.savefig(
    gc_file,
    dpi=300
)

plt.close()

print("\nGC graph saved to:")
print(gc_file)


# ============================================================
# GRAPH 2 — AVERAGE SEQUENCE LENGTH
# ============================================================

plt.figure(figsize=(9, 6))

plt.bar(
    summary.index,
    summary["Average_Length"]
)

plt.title("Average Sequence Length by Dataset")
plt.xlabel("Dataset")
plt.ylabel("Average Sequence Length")

plt.xticks(rotation=20)

plt.tight_layout()

length_file = "output/results/average_sequence_length.png"

plt.savefig(
    length_file,
    dpi=300
)

plt.close()

print("\nSequence length graph saved to:")
print(length_file)


# ============================================================
# GRAPH 3 — NUMBER OF FILES
# ============================================================

plt.figure(figsize=(9, 6))

plt.bar(
    summary.index,
    summary["Files"]
)

plt.title("Number of DNA Sequences by Dataset")
plt.xlabel("Dataset")
plt.ylabel("Number of FASTA Files")

plt.xticks(rotation=20)

plt.tight_layout()

files_graph = "output/results/dataset_file_count.png"

plt.savefig(
    files_graph,
    dpi=300
)

plt.close()

print("\nFile count graph saved to:")
print(files_graph)


# ============================================================
# FINISHED
# ============================================================

print("\n" + "=" * 70)
print("RESULTS ANALYSIS COMPLETED")
print("=" * 70)