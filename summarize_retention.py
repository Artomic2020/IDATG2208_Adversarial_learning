import pandas as pd

df = pd.read_csv("results/efficiency/training_efficiency_runs.csv")

# Calculate retention for each individual run
df["retention_pct"] = (
    df["pgd20_accuracy_pct"] / df["clean_accuracy_pct"]
) * 100

# Calculate absolute accuracy degradation
df["accuracy_drop_pp"] = (
    df["clean_accuracy_pct"] - df["pgd20_accuracy_pct"]
)

# Group equivalent experimental configurations
groups = [
    "dataset", "model", "method",
    "pgd_steps", "rho", "budget_min", "legacy"
]

summary = df.groupby(groups, dropna=False).agg(
    n=("seed", "nunique"),
    clean_mean=("clean_accuracy_pct", "mean"),
    robust_mean=("pgd20_accuracy_pct", "mean"),
    retention_mean=("retention_pct", "mean"),
    retention_std=("retention_pct", "std"),
    accuracy_drop=("accuracy_drop_pp", "mean")
).reset_index()

print(summary.round(2).to_string(index=False))

summary.to_csv(
    "results/efficiency/accuracy_retention_summary.csv",
    index=False
)