import json
from pathlib import Path


def main():
    """Print the principal saved dataset, experiment, and uplift results, returning None."""
    d = json.loads(Path("results/metrics.json").read_text())
    e = d["experiment"]
    u = d.get("uplift", {})
    print("DATASET", d.get("dataset"))
    print("SAMPLING", u.get("sampling"))
    print("N_PER_GROUP", e["data_quality"]["n_control"], e["data_quality"]["n_treatment"])
    print("SRM_P_VALUE", e["srm"]["p_value"])
    print("MAX_ABS_SMD", e["randomization"]["max_abs_smd"])
    print("POWER_MDE", e["power_analysis"])
    print("ASSUMPTIONS", d.get("assumptions"))
    for k in ["conversion", "visit"]:
        print(k.upper(), e[k])
    print("BH_ADJUSTED_RESULTS", e["multiple_testing"])
    print("SHIP_DECISION", d.get("ship_decision"))
    print("SHIP_REASON", d.get("ship_reason"))
    print("BEST_UPLIFT_MODEL", u.get("best_model"))
    print("BEST_MODEL_STATISTICALLY_TIED", u.get("best_model_statistically_tied"))
    print("PAIRED_BOOTSTRAP_COMPARISONS", u.get("paired_bootstrap_comparisons"))
    for m, v in u.get("models", {}).items():
        print(
            "MODEL",
            m,
            "AUUC",
            v.get("auuc"),
            "BOOTSTRAP_CI",
            v.get("bootstrap_ci_95"),
            "SECOND_SEED_AUUC",
            v.get("second_seed_auuc"),
            "TOP_K",
            v.get("uplift_at_top_k"),
            "SHARE",
            v.get("incremental_share_vs_random"),
        )
    print("VISIT_TARGET_MODELS", u.get("visit_target_models"))


if __name__ == "__main__":
    main()
