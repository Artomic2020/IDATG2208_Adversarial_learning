import pandas as pd

# Read previously compiled experimental results
df = pd.read_csv("results/efficiency/training_efficiency_runs.csv")

# Group runs by experimental configuration
summary = df.groupby(
    ["dataset", "model", "method", "pgd_steps", "rho", "budget_min", "legacy"],
    dropna=False
).agg(
    seeds=("seed", "nunique"),
    clean_mean=("clean_accuracy_pct", "mean"),
    clean_std=("clean_accuracy_pct", "std"),
    robust_mean=("pgd20_accuracy_pct", "mean"),
    robust_std=("pgd20_accuracy_pct", "std"),
    time_mean=("training_minutes", "mean")
).reset_index()

# Round values for presentation
summary = summary.round(2)

# Display and save compiled results
print(summary.to_string(index=False))

summary.to_csv(
    "results/efficiency/accuracy_summary.csv",
    index=False
)

# Select the five-seed experiments
table = summary[summary["seeds"] == 5].copy()

# Format accuracy as mean +/- standard deviation
for metric in ["clean", "robust"]:
    table[metric] = table.apply(
        lambda r: f"${r[f'{metric}_mean']:.2f} "
                  f"\\pm {r[f'{metric}_std']:.2f}$",
        axis=1
    )

table = table[
    ["dataset", "model", "method", "clean", "robust", "time_mean"]
]

table.columns = [
    "Dataset", "Model", "Method",
    "Clean (\\%)", "Robust (\\%)", "Time (min)"
]

latex = table.to_latex(index=False, escape=False)

with open("results/efficiency/accuracy_table.tex", "w") as f:
    f.write(latex)

print(latex)