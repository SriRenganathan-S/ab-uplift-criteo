import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .data import load, fetch
from .stats import (
    two_prop_ztest,
    diff_ci,
    srm,
    benjamini_hochberg,
    closed_form_mde,
    required_treatment_n,
)


def check_segment_treatment_shares(segments, overall_share, tolerance=0.01):
    """Raise when a segment treatment share is too far from the overall share."""
    invalid = [
        segment
        for segment in segments
        if abs(segment["treatment_share"] - overall_share) > tolerance
    ]
    if invalid:
        details = ", ".join(
            f"{segment['feature']} {segment['bin_label']}={segment['treatment_share']:.4f}"
            for segment in invalid
        )
        raise ValueError(
            f"Segment treatment share differs from overall share by more than "
            f"{tolerance:.2%}: {details}"
        )


def analyze(df):
    """Analyze treatment effects, balance, segments, testing, and power for DataFrame df."""
    t = df.treatment.astype(int).to_numpy()
    y = df.conversion.astype(int).to_numpy()
    nt = int(t.sum())
    nc = int((1 - t).sum())
    cov = [
        c for c in df.columns if c not in {"treatment", "conversion", "visit", "spend", "exposure"}
    ]
    smd = {}
    for c in cov:
        a = df.loc[t == 1, c].to_numpy()
        b = df.loc[t == 0, c].to_numpy()
        den = np.sqrt((np.var(a) + np.var(b)) / 2)
        smd[c] = float((np.mean(a) - np.mean(b)) / den) if den else 0.0
    conv = two_prop_ztest(int(y[t == 1].sum()), nt, int(y[t == 0].sum()), nc)
    conv["ci_95"] = diff_ci(int(y[t == 1].sum()), nt, int(y[t == 0].sum()), nc)
    visit_col = "visit" if "visit" in df else None
    # Keep the secondary test explicit when a compatible extract omits visit.
    if visit_col:
        visit = two_prop_ztest(
            int(df.loc[t == 1, visit_col].sum()), nt, int(df.loc[t == 0, visit_col].sum()), nc
        )
        visit["ci_95"] = diff_ci(
            int(df.loc[t == 1, visit_col].sum()), nt, int(df.loc[t == 0, visit_col].sum()), nc
        )
    else:
        visit = {"available": False}
    segments = []
    pvals = []
    for c in cov:
        try:
            q = pd.qcut(df[c], 4, duplicates="drop")
        except Exception:
            continue
        for bin_number, (lev, g) in enumerate(
            df.assign(_q=q).groupby("_q", observed=True), start=1
        ):
            if len(g) > 0.5 * len(df) or len(g) < 0.05 * len(df):
                continue
            if g.treatment.nunique() < 2:
                continue
            bin_label = f"[{lev.left:g}, {lev.right:g}]"
            z = two_prop_ztest(
                int(g.loc[g.treatment == 1, "conversion"].sum()),
                int((g.treatment == 1).sum()),
                int(g.loc[g.treatment == 0, "conversion"].sum()),
                int((g.treatment == 0).sum()),
            )
            segments.append(
                {
                    "feature": c,
                    "bin": bin_number,
                    "label": "exploratory",
                    "bin_label": bin_label,
                    "n": int(len(g)),
                    "n_treated": int((g.treatment == 1).sum()),
                    "n_control": int((g.treatment == 0).sum()),
                    "treatment_share": float(g.treatment.mean()),
                    "lift": z["absolute_lift"],
                    "raw_p_value": z["p_value"],
                }
            )
            pvals.append(z["p_value"])
    check_segment_treatment_shares(segments, t.mean())
    family_pvals = ([visit["p_value"]] if visit.get("available", True) else []) + pvals
    bh = benjamini_hochberg(family_pvals)
    visit_bh = bh[0] if visit.get("available", True) else None
    if visit_bh is not None:
        visit_bh.update({"feature": "visit", "label": "secondary"})
    bh_segments = bh[1:] if visit.get("available", True) else bh
    for x, b in zip(segments, bh_segments):
        x.update(b)
        b.update(
            {
                "feature": x["feature"],
                "bin": x["bin"],
                "bin_label": x["bin_label"],
                "label": "exploratory",
            }
        )
    pc = conv["control_rate"]
    ratio = nc / nt
    mde = closed_form_mde(pc, nt, nc, 0.05, 0.80)
    chosen = 0.001
    required = required_treatment_n(pc, chosen, ratio, 0.05, 0.80)
    return {
        "data_quality": {
            "missing_values": int(df.isna().sum().sum()),
            "duplicates": int(df.duplicated().sum()),
            "n_rows": len(df),
            "n_treatment": nt,
            "n_control": nc,
        },
        "srm": {
            **srm(nt, nc, 0.85),
            "design_ratio_source": (
                "Criteo AI Lab Criteo Uplift v2.1 documentation; treatment assignment ratio 0.85"
            ),
        },
        "randomization": {
            "smd": smd,
            "max_abs_smd": max(abs(x) for x in smd.values()) if smd else 0,
            "flagged_features": [k for k, v in smd.items() if abs(v) > 0.1],
        },
        "conversion": conv,
        "visit": visit,
        "hypotheses": {
            "primary_null": "control and treatment conversion rates are equal",
            "primary_alternative": "control and treatment conversion rates are unequal",
        },
        "segments": segments,
        "multiple_testing": {
            "family": "visit plus all exploratory segment tests",
            "visit_bh": visit_bh,
            "bh": bh_segments,
        },
        "power_analysis": {
            "method": "closed-form two-proportion normal approximation with unequal allocation",
            "alpha": 0.05,
            "power": 0.80,
            "allocation_ratio_control_to_treatment": ratio,
            "observed_n_mde_absolute": mde,
            "observed_n_mde_relative": mde / pc,
            "chosen_mde_absolute": chosen,
            "chosen_mde_relative": chosen / pc,
            "required_treatment_n_for_chosen_mde": required,
            "required_control_n_for_chosen_mde": int(np.ceil(required * ratio)),
        },
    }


def main():
    """Run local-data experiment analysis and write results/metrics.json, returning None."""
    Path("results/figures").mkdir(parents=True, exist_ok=True)
    df = load(fetch())
    r = analyze(df)
    existing = (
        json.loads(Path("results/dataset.json").read_text())
        if Path("results/dataset.json").exists()
        else {}
    )
    cfg = yaml.safe_load(Path("config.yaml").read_text())
    c = r["conversion"]
    ci = c["ci_95"]
    value = float(cfg["value_per_conversion"])
    cost = float(cfg["cost_per_treated_user"])
    incremental = {
        "point": c["absolute_lift"] * value,
        "ci_lower": ci["lower"] * value,
        "ci_upper": ci["upper"] * value,
    }
    breakeven = None if c["absolute_lift"] == 0 else cost / c["absolute_lift"]
    ship = bool(c["p_value"] < cfg["alpha"] and incremental["ci_lower"] > cost)
    reason = (
        "p-value is below alpha and the lower 95% CI incremental value per treated user "
        "exceeds cost_per_treated_user"
        if ship
        else "the lower 95% CI incremental value per treated user does not exceed "
        "cost_per_treated_user or the test is not significant"
    )
    out = {
        "dataset": existing,
        "experiment": r,
        "assumptions": {
            "value_per_conversion": value,
            "cost_per_treated_user": cost,
            "incremental_value_per_treated_user": incremental,
            "break_even_value_per_conversion": breakeven,
        },
        "ship_decision": "SHIP" if ship else "DO NOT SHIP (blanket rollout)",
        "ship_reason": reason,
    }
    Path("results/metrics.json").write_text(json.dumps(out, indent=2, allow_nan=False))
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
