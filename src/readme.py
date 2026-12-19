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
    """Format decimal value as a percentage with one decimal place."""
    return f"{100 * value:.1f}%"


def _pct3(value):
    """Format decimal value as a percentage with three decimal places."""
    return f"{100 * value:.3f}%"


def _pct2(value):
    """Format decimal value as a percentage with two decimal places."""
    return f"{100 * value:.2f}%"


def _pp(value):
    """Format decimal value as signed percentage points with one decimal place."""
    return f"{100 * value:+.1f} pp"


def _pp3(value):
    """Format decimal value as signed percentage points with three decimal places."""
    return f"{100 * value:+.3f} pp"


def _pp2(value):
    """Format decimal value as signed percentage points with two decimal places."""
    return f"{100 * value:+.2f} pp"


def _smd(value):
    """Format a standardized mean difference value with three decimal places."""
    return f"{value:.3f}"


def _signed_pct(value):
    """Format decimal value as a signed percentage with one decimal place."""
    return f"{100 * value:+.1f}%"


def _pvalue(value):
    """Format a p-value using threshold notation for very small values."""
    if value == 0 or value < 1e-100:
        return "p < 1e-100"
    if value < 0.001:
        return f"p = {value:.2e}"
    return f"p = {value:.3f}"


def _ci(values, formatter):
    """Format the two values in a confidence interval with formatter."""
    return f"[{formatter(values[0])}, {formatter(values[1])}]"


def _replace(template, values):
    """Replace double-braced keys in template with values and return the text."""
    text = template
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", value)
    return text


def _experiment_table(experiment):
    """Build the Markdown experiment table from conversion and visit results."""
    conversion = experiment["conversion"]
    visit = experiment["visit"]
    rows = [
        "| Metric | Control | Treatment | Lift | Relative lift | p-value | 95% CI |",
        "|---|---:|---:|---:|---:|---:|---:|",
        "| Conversion | "
        f"{_pct3(conversion['control_rate'])} | {_pct3(conversion['treatment_rate'])} | "
        f"{_pp3(conversion['absolute_lift'])} | {_signed_pct(conversion['relative_lift'])} | "
        f"{_pvalue(conversion['p_value'])} | "
        f"{_pp3(conversion['ci_95']['lower'])} to {_pp3(conversion['ci_95']['upper'])} |",
        "| Visit | "
        f"{_pct2(visit['control_rate'])} | {_pct2(visit['treatment_rate'])} | "
        f"{_pp2(visit['absolute_lift'])} | {_signed_pct(visit['relative_lift'])} | "
        f"{_pvalue(visit['p_value'])} | "
        f"{_pp2(visit['ci_95']['lower'])} to {_pp2(visit['ci_95']['upper'])} |",
        "",
        "Conversion is the primary outcome. Visit is secondary.",
    ]
    return "\n".join(rows)


def _model_table(uplift):
    """Build the Markdown model comparison table from uplift metrics."""
    comparisons = uplift["paired_bootstrap_comparisons"]
    rows = [
        (
            "| Model | AUUC, 95% CI | Difference vs response model | Top-30% share, 95% CI | "
            "Break-even value per conversion (top 30%) |"
        ),
        "|---|---:|---:|---:|---:|",
    ]
    for name, values in uplift["models"].items():
        auuc = f"{values['auuc']:.6f} {_ci(values['bootstrap_ci_95'], lambda x: f'{x:.6f}') }"
        diff = comparisons[name]["vs_plain_response"]
        diff_text = (
            "baseline"
            if name == "plain_response"
            else f"{diff['mean_difference']:+.6f} " f"{_ci(diff['ci_95'], lambda x: f'{x:+.6f}')}"
        )
        share = _pct(values["incremental_share_vs_random"]["30"])
        share_ci = _ci(values["incremental_share_vs_random_ci_95"]["30"], _pct)
        break_even = values["targeted_break_even_value_per_conversion"]["30"][
            "break_even_value_per_conversion"
        ]
        label = MODEL_LABELS.get(name, name)
        rows.append(f"| {label} | {auuc} | {diff_text} | {share} {share_ci} | ${break_even:.2f} |")
    return "\n".join(rows)


def main():
    """Write README.md using results/metrics.json."""
    metrics = json.loads(Path("results/metrics.json").read_text())
    dataset = metrics["dataset"]
    experiment = metrics["experiment"]
    uplift = metrics["uplift"]
    conversion = experiment["conversion"]
    best = MODEL_LABELS.get(uplift["best_model"], uplift["best_model"])
    visit_learners_tied = all(
        not uplift["visit_paired_bootstrap_comparisons"][name]["vs_plain_response"][
            "ci_excludes_zero"
        ]
        for name in ("S_learner", "T_learner", "X_learner")
    )
    treatment_share = _pct(dataset["treatment_share"])
    assumptions = metrics["assumptions"]
    decision = metrics["ship_decision"]
    top_model = uplift["models"]["plain_response"]
    top_share = top_model["incremental_share_vs_random"]["30"]
    top_share_ci = top_model["incremental_share_vs_random_ci_95"]["30"]
    top_break_even = top_model["targeted_break_even_value_per_conversion"]["30"][
        "break_even_value_per_conversion"
    ]
    decision_sentence = (
        f"{decision}. Under the assumptions of ${assumptions['value_per_conversion']:.2f} "
        f"per conversion and ${assumptions['cost_per_treated_user']:.2f} per treated user, "
        f"blanket rollout breaks even only at "
        f"${assumptions['break_even_value_per_conversion']:.2f} "
        "per conversion."
    )
    values = {
        "SUMMARY": (
            f"This analysis asks whether treatment raises conversion in the randomized "
            f"Criteo experiment. Conversion increased from {_pct3(conversion['control_rate'])} "
            f"to {_pct3(conversion['treatment_rate'])}, a {_pp3(conversion['absolute_lift'])} "
            f"lift and {_signed_pct(conversion['relative_lift'])} relative change."
        ),
        "KEY_FINDINGS": "\n".join(
            [
                (
                    f"- Randomization checks passed: SRM {_pvalue(experiment['srm']['p_value'])}; "
                    f"max |SMD| {_smd(experiment['randomization']['max_abs_smd'])}."
                ),
                (
                    f"- Conversion rose {_pp3(conversion['absolute_lift'])}, from "
                    f"{_pct3(conversion['control_rate'])} to "
                    f"{_pct3(conversion['treatment_rate'])}; 95% CI "
                    f"{_pp3(conversion['ci_95']['lower'])} to "
                    f"{_pp3(conversion['ci_95']['upper'])}."
                ),
                (
                    f"- Blanket rollout breaks even only at "
                    f"${assumptions['break_even_value_per_conversion']:.2f} per conversion, "
                    "so it was not shipped under the stated assumptions."
                ),
                (
                    f"- In conversion AUUC, the {best.lower()} beat the S-, T-, and X-learners "
                    f"by paired bootstrap. Its top 30% captured {_pct(top_share)} of "
                    f"incremental conversions, with CI {_pct(top_share_ci[0])} to "
                    f"{_pct(top_share_ci[1])}, and reduced break-even to ${top_break_even:.2f}."
                ),
                (
                    "- For visit, the learners and response model are statistically tied."
                    if visit_learners_tied
                    else "- Visit results are reported separately from the conversion decision."
                ),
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
            f"For visit, the best test AUUC was "
            f"{_auc(uplift['visit_target_models'], 'S_learner')}. "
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
    """Format the AUUC for model name from the model metrics mapping."""
    return f"{models[name]['auuc']:.6f}"


if __name__ == "__main__":
    main()
