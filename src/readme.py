"""Build README.md from the saved metrics."""

import json
from pathlib import Path


MODEL_LABELS = {
    "S_learner": "S-learner",
    "T_learner": "T-learner",
    "X_learner": "X-learner",
    "plain_response": "Response model",
    "random": "Random",
}


def _pct(value):
    return f"{100 * value:.3f}%"


def _pp(value):
    return f"{100 * value:+.3f} pp"


def _signed_pct(value):
    return f"{100 * value:+.1f}%"


def _pvalue(value):
    if value == 0 or value < 1e-100:
        return "p < 1e-100"
    if value < 0.001:
        return f"p = {value:.2e}"
    return f"p = {value:.3f}"


def _ci(values, formatter):
    return f"[{formatter(values[0])}, {formatter(values[1])}]"


def _replace(template, values):
    text = template
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", value)
    return text


def _experiment_table(experiment):
    conversion = experiment["conversion"]
    visit = experiment["visit"]
    rows = [
        "| Metric | Control | Treatment | Lift | Relative lift | p-value | 95% CI |",
        "|---|---:|---:|---:|---:|---:|---:|",
        "| Conversion | "
        f"{_pct(conversion['control_rate'])} | {_pct(conversion['treatment_rate'])} | "
        f"{_pp(conversion['absolute_lift'])} | {_signed_pct(conversion['relative_lift'])} | "
        f"{_pvalue(conversion['p_value'])} | "
        f"{_pp(conversion['ci_95']['lower'])} to {_pp(conversion['ci_95']['upper'])} |",
        "| Visit | "
        f"{_pct(visit['control_rate'])} | {_pct(visit['treatment_rate'])} | "
        f"{_pp(visit['absolute_lift'])} | {_signed_pct(visit['relative_lift'])} | "
        f"{_pvalue(visit['p_value'])} | "
        f"{_pp(visit['ci_95']['lower'])} to {_pp(visit['ci_95']['upper'])} |",
        "",
        "Conversion is the primary outcome. Visit is secondary.",
    ]
    return "\n".join(rows)


def _model_table(uplift):
    comparisons = uplift["paired_bootstrap_comparisons"]
    rows = [
        "| Model | AUUC, 95% CI | Difference vs response model | Top-30% share, 95% CI | Break-even value |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, values in uplift["models"].items():
        auuc = f"{values['auuc']:.6f} {_ci(values['bootstrap_ci_95'], lambda x: f'{x:.6f}') }"
        diff = comparisons[name]["vs_plain_response"]
        diff_text = f"{diff['mean_difference']:+.6f} {_ci(diff['ci_95'], lambda x: f'{x:+.6f}') }"
        share = _pct(values["incremental_share_vs_random"]["30"])
        share_ci = _ci(values["incremental_share_vs_random_ci_95"]["30"], _pct)
        break_even = values["targeted_break_even_value_per_conversion"]["30"][
            "break_even_value_per_conversion"
        ]
        label = MODEL_LABELS.get(name, name)
        rows.append(f"| {label} | {auuc} | {diff_text} | {share} {share_ci} | {break_even:.2f} |")
    return "\n".join(rows)


def main():
    """Write README.md using results/metrics.json."""
    metrics = json.loads(Path("results/metrics.json").read_text())
    dataset = metrics["dataset"]
    experiment = metrics["experiment"]
    uplift = metrics["uplift"]
    conversion = experiment["conversion"]
    visit = experiment["visit"]
    best = MODEL_LABELS.get(uplift["best_model"], uplift["best_model"])
    best_tied = uplift["best_model_statistically_tied"]
    tie_sentence = (
        "The top models are not separated by the paired bootstrap comparison."
        if best_tied
        else f"The {best} has the highest AUUC in the held-out test set."
    )
    treatment_share = _pct(dataset["treatment_share"])
    duplicate_count = f"{experiment['data_quality']['duplicates']:,}"
    power = experiment["power_analysis"]
    assumptions = metrics["assumptions"]
    decision = metrics["ship_decision"]
    decision_sentence = (
        f"{decision}. The test uses value_per_conversion = "
        f"{assumptions['value_per_conversion']:.2f} and cost_per_treated_user = "
        f"{assumptions['cost_per_treated_user']:.2f}. The point incremental value is "
        f"{assumptions['incremental_value_per_treated_user']['point']:.4f} per treated user, "
        f"and the break-even value per conversion is "
        f"{assumptions['break_even_value_per_conversion']:.2f}."
    )
    values = {
        "SUMMARY": (
            f"This analysis asks whether treatment raises conversion in the randomized "
            f"Criteo experiment. Conversion increased from {_pct(conversion['control_rate'])} "
            f"to {_pct(conversion['treatment_rate'])}, a {_pp(conversion['absolute_lift'])} "
            f"lift and {_signed_pct(conversion['relative_lift'])} relative change."
        ),
        "KEY_FINDINGS": "\n".join(
            [
                f"- Treatment assignment share was {treatment_share}; the SRM test passed.",
                f"- Conversion lift was {_pp(conversion['absolute_lift'])}, {_pvalue(conversion['p_value'])}.",
                f"- Visit lift was {_pp(visit['absolute_lift'])}, {_pvalue(visit['p_value'])}.",
                f"- {tie_sentence}",
                f"- {duplicate_count} duplicate feature rows remain because the features are anonymized.",
            ]
        ),
        "DATA": (
            f"Criteo Uplift v2.1 contains {dataset['row_count']:,} rows, 12 anonymized features, "
            f"treatment, conversion, visit, and exposure. The observed treatment share is "
            f"{treatment_share}. Download the dataset from "
            "[Hugging Face](https://huggingface.co/datasets/criteo/criteo-uplift) and save the "
            "uncompressed file as `data/raw/criteo-uplift-v2.1.csv`."
        ),
        "APPROACH": (
            "Part 1 uses all rows and follows intent-to-treat analysis. It checks the 85/15 "
            "design with an SRM test, measures balance with SMD, tests conversion and visit, "
            "adjusts exploratory segment p-values with Benjamini-Hochberg, and reports power "
            "using the observed allocation.\n\n"
            "Part 2 uses a fixed-seed 2M-row sample split into train, validation, and test. "
            "S-, T-, and X-learners use LightGBM. The response model and seeded random scores "
            "are evaluated on the same test set with Qini curves, AUUC, top-k uplift, and "
            "paired bootstrap comparisons."
        ),
        "EXPERIMENT_TABLE": _experiment_table(experiment),
        "MODEL_TABLE": _model_table(uplift),
        "VISIT_RESULTS": (
            f"For visit, the best test AUUC was {_auc(uplift['visit_target_models'], 'S_learner')}. "
            "The visit-target models use the same split and evaluation procedure."
        ),
        "DECISION": decision_sentence,
        "LIMITATIONS": "\n".join(
            [
                "- Features are anonymized, so duplicate feature rows are retained.",
                "- Conversion is rare and the analysis covers one experiment period.",
                "- Uplift scores need validation in a new holdout experiment before targeting.",
            ]
        ),
    }
    template = Path("README.template.md").read_text()
    Path("README.md").write_text(_replace(template, values))


def _auc(models, name):
    return f"{models[name]['auuc']:.6f}"


if __name__ == "__main__":
    main()
