
import csv
import sys
import time
from pathlib import Path

# Find the project folders
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "week11_reference"))

from evalkit import load_model, generate, label

import json

# Load the original 10 golden questions
with open(ROOT / "data" / "golden.json", "r", encoding="utf-8") as f:
    golden = json.load(f)

# Five configurations from Week 11
CONFIGS = {
    "greedy": {"greedy": True},
    "T=0.3": {
        "temperature": 0.3,
        "top_k": 0,
        "top_p": 1.0
    },
    "T=1.2": {
        "temperature": 1.2,
        "top_k": 0,
        "top_p": 1.0
    },
    "T=1.2 + k=10": {
        "temperature": 1.2,
        "top_k": 10,
        "top_p": 1.0
    },
    "T=1.2 + p=0.9": {
        "temperature": 1.2,
        "top_k": 0,
        "top_p": 0.9
    }
}

# Load model once
print("Loading Qwen model...")
tok, model = load_model()
model.eval()
print("Model loaded!")

raw_results = []

# Run 20 samples per configuration:
# 10 questions x 2 runs
for setting_name, setting in CONFIGS.items():

    print(f"\nRunning: {setting_name}")

    for question_index, item in enumerate(golden):

        for run_number in range(2):
            seed = question_index * 2 + run_number

            start = time.perf_counter()

            answer = generate(
                tok,
                model,
                item["question"],
                setting,
                seed
            )

            elapsed = time.perf_counter() - start
            result_label = label(item, answer)

            raw_results.append({
                "setting": setting_name,
                "question_id": item["id"],
                "question": item["question"],
                "run": run_number + 1,
                "seed": seed,
                "answer": answer,
                "latency_seconds": round(elapsed, 2),
                "label": result_label,
                "reviewed_label": ""
            })

            print(
                f"{setting_name} | {item['id']} | "
                f"Run {run_number + 1} | {result_label}"
            )

# Save raw results separately
raw_path = ROOT / "data" / "balanced_sweep_raw.csv"

with open(raw_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=raw_results[0].keys())
    writer.writeheader()
    writer.writerows(raw_results)

# Calculate summary
summary = []

for setting_name in CONFIGS:
    rows = [
        row for row in raw_results
        if row["setting"] == setting_name
    ]

    correct = sum(row["label"] == "correct" for row in rows)
    hallucinations = sum(
        row["label"] == "hallucination" for row in rows
    )

    summary.append({
        "setting": setting_name,
        "samples": len(rows),
        "correct": correct,
        "hallucination": hallucinations,
        "pass_rate_%": round(correct / len(rows) * 100, 2)
    })

summary_path = ROOT / "data" / "balanced_sweep_summary.csv"

with open(summary_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=summary[0].keys())
    writer.writeheader()
    writer.writerows(summary)

print("\n========== BALANCED SWEEP SUMMARY ==========")

for row in summary:
    print(row)

print("\nAll five configurations have 20 samples each.")
print("Saved:", raw_path)
print("Saved:", summary_path)
