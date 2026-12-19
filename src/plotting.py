"""Create the figures used in the report."""

import json
from pathlib import Path

import matplotlib.pyplot as plt


MODEL_LABELS = {
    "S_learner": "S-learner",
    "T_learner": "T-learner",
    "X_learner": "X-learner",
    "plain_response": "Response model",
    "random": "Random",
}


def _style():
    """Set the shared figure style."""
    plt.style.use("seaborn-v0_8-whitegrid")


def _save(fig, name):
    """Save matplotlib figure fig under results/figures with filename name, returning None."""
    fig.tight_layout()
    fig.savefig(Path("results/figures") / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _smd(metrics):
    """Plot standardized mean differences from experiment metrics and save the figure."""
    values = metrics["experiment"]["randomization"]["smd"]
    names = list(values)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(names, [values[name] for name in names], color="#4C78A8", label="SMD")
    ax.axhline(0.1, color="#E45756", linestyle="--", label="|SMD| = 0.1")
    ax.axhline(-0.1, color="#E45756", linestyle="--")
    ax.set_title("Covariate balance")
    ax.set_xlabel("Feature")
    ax.set_ylabel("Standardized mean difference")
    ax.legend()
    _save(fig, "smd.png")


def _segments(metrics):
    """Plot exploratory segment lifts from experiment metrics and save the figure."""
    segments = metrics["experiment"]["segments"]
    ordered = sorted(segments, key=lambda row: row["lift"])
    labels = [f"{row['feature']} {row['bin_label']}" for row in ordered]
    lifts = [100 * row["lift"] for row in ordered]
    colors = ["#E45756" if row["reject_fdr_05"] else "#B8C4D0" for row in ordered]
    fig, ax = plt.subplots(figsize=(9, 11))
    ax.barh(labels, lifts, color=colors, label="Segment lift")
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.set_title("Exploratory conversion lift by feature quartile")
    ax.set_xlabel("Lift, percentage points")
    ax.set_ylabel("Feature quartile")
    ax.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color="#E45756", label="BH significant"),
            plt.Rectangle((0, 0), 1, 1, color="#B8C4D0", label="Not BH significant"),
        ]
    )
    _save(fig, "segment_lift.png")


def _qini(metrics):
    """Plot model Qini curves from uplift metrics and save the figure."""
    models = metrics["uplift"]["models"]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for name, values in models.items():
        curve = values["qini_curve"]
        ax.plot(
            curve["fraction"],
            curve["incremental_conversions"],
            label=MODEL_LABELS.get(name, name),
        )
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_title("Qini curve on the test set")
    ax.set_xlabel("Share of test population targeted")
    ax.set_ylabel("Cumulative incremental conversions")
    ax.legend()
    _save(fig, "qini_curve.png")


def _deciles(metrics):
    """Plot model uplift by score decile from uplift metrics and save the figure."""
    models = metrics["uplift"]["models"]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for name, values in models.items():
        deciles = values["uplift_by_decile"]
        ax.plot(
            [row["decile"] for row in deciles],
            [100 * row["uplift"] for row in deciles],
            marker="o",
            label=MODEL_LABELS.get(name, name),
        )
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_title("Conversion uplift by score decile")
    ax.set_xlabel("Score decile, highest first")
    ax.set_ylabel("Uplift, percentage points")
    ax.legend()
    _save(fig, "uplift_by_decile.png")


def make():
    """Write the report figures from metrics.json."""
    _style()
    output_dir = Path("results/figures")
    output_dir.mkdir(parents=True, exist_ok=True)
    with Path("results/metrics.json").open() as handle:
        metrics = json.load(handle)
    _smd(metrics)
    _segments(metrics)
    _qini(metrics)
    _deciles(metrics)


if __name__ == "__main__":
    make()
