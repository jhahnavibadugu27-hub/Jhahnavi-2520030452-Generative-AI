# Week 12 - Skill 12

## Goal
Use Week 11 measurements to select generation defaults, record the decision in ADR-001, and label the work as release v0.2.

## Folder contents
- `data/`: your actual Week 11 CSV files, golden set, and pass-rate image.
- `src/analyze_week12.py`: analyzes the supplied CSV evidence and creates a JSON report and chart.
- `reports/ADR-001.md`: decision record based on your measured results.
- `reports/week12_analysis.json`: generated analysis (created when you run the script).
- `reports/week12_pass_rate.png`: generated chart (created when you run the script).
- `week11_reference/`: copies of the Week 11 Python files and requirements.

## Run in Ubuntu
From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install pandas matplotlib
python3 src/analyze_week12.py
```

If your Ubuntu environment does not have `python3-venv`, install it with:
```bash
sudo apt update
sudo apt install python3-venv
```

## Expected result
The best reported setting should be `greedy` with a 70% pass rate. The script also reports that sample sizes are unequal and writes the analysis outputs into `reports/`.

## Important
Do not change the supplied Week 11 CSV values to make the result look better. The ADR marks the decision provisional because the greedy setting has fewer samples and labels have not been manually reviewed.
