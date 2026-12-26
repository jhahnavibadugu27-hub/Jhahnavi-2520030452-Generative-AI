"""
Week 12 / Skill 12
Analyze Week 11 sampling results and produce evidence for ADR-001.
Run from the week12_skill12 project root:
    python3 src/analyze_week12.py
"""
from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"

def main():
    summary_path = DATA / "sweep_summary.csv"
    raw_path = DATA / "sweep_raw.csv"

    if not summary_path.exists() or not raw_path.exists():
        raise FileNotFoundError(
            "Expected data/sweep_summary.csv and data/sweep_raw.csv. "
            "Keep the supplied Week 11 CSV files inside the data folder."
        )

    summary = pd.read_csv(summary_path)
    raw = pd.read_csv(raw_path)

    required_summary = {"setting", "pass_rate_%", "correct", "hallucination"}
    required_raw = {"setting", "qid", "seed", "label", "words", "answer"}
    if not required_summary.issubset(summary.columns):
        raise ValueError(f"Summary CSV must contain: {sorted(required_summary)}")
    if not required_raw.issubset(raw.columns):
        raise ValueError(f"Raw CSV must contain: {sorted(required_raw)}")

    sample_counts = raw.groupby("setting").size().rename("raw_samples")
    raw_correct = raw.assign(is_correct=raw["label"].eq("correct")).groupby("setting")["is_correct"].sum()
    raw_hallucinations = raw.assign(is_hallucination=raw["label"].eq("hallucination")).groupby("setting")["is_hallucination"].sum()

    result = summary.merge(sample_counts, on="setting", how="left")
    result = result.merge(raw_correct.rename("raw_correct"), on="setting", how="left")
    result = result.merge(raw_hallucinations.rename("raw_hallucinations"), on="setting", how="left")
    result["raw_pass_rate_%"] = (result["raw_correct"] / result["raw_samples"] * 100).round(1)
    result = result.sort_values(["pass_rate_%", "correct"], ascending=False)

    best = result.iloc[0]
    sample_sizes = {str(k): int(v) for k, v in sample_counts.items()}
    equal_sample_sizes = len(set(sample_sizes.values())) == 1

    report = {
        "project": "Week 12 - Skill 12",
        "decision_candidate": str(best["setting"]),
        "highest_reported_pass_rate_percent": float(best["pass_rate_%"]),
        "reported_correct": int(best["correct"]),
        "reported_hallucinations": int(best["hallucination"]),
        "raw_sample_counts": sample_sizes,
        "equal_sample_sizes": equal_sample_sizes,
        "limitations": [
            "The greedy setting has 10 raw samples; each other setting has 20.",
            "Labels in sweep_raw.csv are automated labels; reviewed_label is empty.",
            "The raw CSV does not contain per-answer latency measurements."
        ],
        "recommendation": (
            "Use greedy decoding (do_sample=False) as the provisional default "
            "because it has the highest reported pass rate. Run a balanced "
            "repeat with the same number of samples per setting before treating "
            "the result as final."
        )
    }

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "week12_analysis.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print("\nWEEK 12 - WEEK 11 RESULTS")
    print(result[["setting", "pass_rate_%", "correct", "hallucination",
                  "raw_samples", "raw_pass_rate_%"]].to_string(index=False))
    print(f"\nBest reported setting: {best['setting']} ({best['pass_rate_%']}%)")
    print(f"Equal sample sizes across settings: {equal_sample_sizes}")
    print(f"Saved: {REPORTS / 'week12_analysis.json'}")

    plt.figure(figsize=(9, 5))
    plt.bar(result["setting"], result["pass_rate_%"])
    plt.title("Week 11 Pass Rate by Sampling Setting")
    plt.xlabel("Sampling setting")
    plt.ylabel("Pass rate (%)")
    plt.xticks(rotation=20, ha="right")
    plt.ylim(0, 100)
    plt.tight_layout()
    chart_path = REPORTS / "week12_pass_rate.png"
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"Saved: {chart_path}")

if __name__ == "__main__":
    main()
