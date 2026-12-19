import json
from pathlib import Path

import numpy as np
import yaml
from sklearn.model_selection import train_test_split
from lightgbm import LGBMClassifier, LGBMRegressor, early_stopping

TOP_K = (10, 20, 30, 50)


def _fit(X, y, seed, eval_X=None, eval_y=None, regression=False):
    """Fit LightGBM on X and y, optionally using eval_X and eval_y for early stopping."""
    cls = LGBMRegressor if regression else LGBMClassifier
    model = cls(
        n_estimators=500,
        max_depth=7,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=100,
        reg_lambda=2.0,
        reg_alpha=0.1,
        verbosity=-1,
        random_state=seed,
        n_jobs=1,
    )
    if eval_X is not None:
        model.fit(X, y, eval_set=[(eval_X, eval_y)], callbacks=[early_stopping(30, verbose=False)])
    else:
        model.fit(X, y)
    return model


def learners(Xtr, ttr, ytr, Xval, tval, yval, Xte, seed=42):
    """Fit S-, T-, and X-learners and return predictions for test features Xte."""
    s = _fit(np.column_stack([Xtr, ttr]), ytr, seed, np.column_stack([Xval, tval]), yval)
    s0 = _fit(Xtr[ttr == 0], ytr[ttr == 0], seed, Xval[tval == 0], yval[tval == 0])
    s1 = _fit(Xtr[ttr == 1], ytr[ttr == 1], seed, Xval[tval == 1], yval[tval == 1])
    ps = (
        s.predict_proba(np.column_stack([Xte, np.ones(len(Xte), dtype=np.int8)]))[:, 1]
        - s.predict_proba(np.column_stack([Xte, np.zeros(len(Xte), dtype=np.int8)]))[:, 1]
    )
    mu1, mu0 = s1.predict_proba(Xte)[:, 1], s0.predict_proba(Xte)[:, 1]
    p = float(ttr.mean())
    d0, d1 = ytr - s0.predict_proba(Xtr)[:, 1], s1.predict_proba(Xtr)[:, 1] - ytr
    d0v, d1v = yval - s0.predict_proba(Xval)[:, 1], s1.predict_proba(Xval)[:, 1] - yval
    x0 = _fit(Xtr[ttr == 1], d0[ttr == 1], seed, Xval[tval == 1], d0v[tval == 1], regression=True)
    x1 = _fit(Xtr[ttr == 0], d1[ttr == 0], seed, Xval[tval == 0], d1v[tval == 0], regression=True)
    xl = (1 - p) * x0.predict(Xte) + p * x1.predict(Xte)
    plain = _fit(Xtr, ytr, seed, Xval, yval).predict_proba(Xte)[:, 1]
    return {"S_learner": ps, "T_learner": mu1 - mu0, "X_learner": xl, "plain_response": plain}


def curve(y, t, score):
    """Return ranked fractions, cumulative uplift, and AUUC for outcome, treatment, and scores."""
    order = np.argsort(-score, kind="mergesort")
    ys, ts = np.asarray(y)[order], np.asarray(t)[order]
    ct = np.cumsum(ts)
    cc = np.cumsum(1 - ts)
    yt = np.cumsum(ys * ts)
    yc = np.cumsum(ys * (1 - ts))
    n = len(ys)
    x = np.arange(1, n + 1, dtype=float) / n
    cumulative = (yt / np.maximum(ct, 1) - yc / np.maximum(cc, 1)) * (ct + cc)
    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return x, cumulative, float(trapz(cumulative, x) / n)


def _slice_metrics(y, t, score, ix):
    """Summarize treated and control counts, rates, and uplift for selected indices ix."""
    yy, tt = np.asarray(y)[ix], np.asarray(t)[ix]
    nt, nc = int(tt.sum()), int((1 - tt).sum())
    tr = float(yy[tt == 1].mean()) if nt else None
    cr = float(yy[tt == 0].mean()) if nc else None
    return {
        "n": int(len(ix)),
        "n_treated": nt,
        "n_control": nc,
        "treated_rate": tr,
        "control_rate": cr,
        "uplift": (tr - cr) if tr is not None and cr is not None else None,
    }


def evaluate(y, t, score, boot=200, seed=42, cost_per_treated_user=None):
    """Evaluate scores with AUUC, intervals, top-k uplift, shares, and break-even values."""
    x, cumulative, auuc = curve(y, t, score)
    rng = np.random.default_rng(seed)
    bootstrap_indices = [rng.integers(0, len(y), len(y)) for _ in range(boot)]
    bs = [
        curve(np.asarray(y)[ix], np.asarray(t)[ix], np.asarray(score)[ix])[2]
        for ix in bootstrap_indices
    ]
    ci = [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))] if bs else [None, None]
    qx = np.linspace(0.01, 1.0, 100)
    qy = np.interp(qx, x, cumulative)
    order = np.argsort(-score, kind="mergesort")
    out = {
        "auuc": auuc,
        "bootstrap_ci_95": ci,
        "qini_curve": {"fraction": qx.tolist(), "incremental_conversions": qy.tolist()},
        "uplift_at_top_k": {},
        "incremental_share_vs_random": {},
        "incremental_share_vs_random_ci_95": {},
        "uplift_by_decile": [],
        "targeted_break_even_value_per_conversion": {},
    }
    whole = (
        np.asarray(y)[np.asarray(t) == 1].mean() - np.asarray(y)[np.asarray(t) == 0].mean()
    ) * len(y)
    for k in TOP_K:
        n = max(1, int(len(y) * k / 100))
        m = _slice_metrics(y, t, score, order[:n])
        m["fraction"] = k / 100
        out["uplift_at_top_k"][str(k)] = m
        out["incremental_share_vs_random"][str(k)] = (
            float(m["uplift"] * n / whole) if whole and m["uplift"] is not None else None
        )
        out["targeted_break_even_value_per_conversion"][str(k)] = {
            "true_uplift": m["uplift"],
            "break_even_value_per_conversion": (
                cost_per_treated_user / m["uplift"]
                if cost_per_treated_user is not None and m["uplift"] and m["uplift"] > 0
                else None
            ),
            "bootstrap_ci_95": None,
        }
    share_boot = {str(k): [] for k in TOP_K}
    be_boot = {str(k): [] for k in TOP_K}
    for ix in bootstrap_indices:
        by, bt, bs = np.asarray(y)[ix], np.asarray(t)[ix], np.asarray(score)[ix]
        bo = np.argsort(-bs, kind="mergesort")
        bw = (by[bt == 1].mean() - by[bt == 0].mean()) * len(by)
        for k in TOP_K:
            bn = max(1, int(len(by) * k / 100))
            bm = _slice_metrics(by, bt, bs, bo[:bn])
            share_boot[str(k)].append(
                float(bm["uplift"] * bn / bw) if bw and bm["uplift"] is not None else np.nan
            )
            if cost_per_treated_user is not None and bm["uplift"] and bm["uplift"] > 0:
                be_boot[str(k)].append(float(cost_per_treated_user / bm["uplift"]))
    for k in TOP_K:
        vals = np.asarray(share_boot[str(k)])
        vals = vals[np.isfinite(vals)]
        out["incremental_share_vs_random_ci_95"][str(k)] = (
            [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]
            if len(vals)
            else [None, None]
        )
        vals = np.asarray(be_boot[str(k)])
        out["targeted_break_even_value_per_conversion"][str(k)]["bootstrap_ci_95"] = (
            [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]
            if len(vals)
            else [None, None]
        )
    for decile, ix in enumerate(np.array_split(order, 10), start=1):
        m = _slice_metrics(y, t, score, ix)
        m["decile"] = decile
        out["uplift_by_decile"].append(m)
    return out


def paired_bootstrap(y, t, predictions, boot=200, seed=42):
    """Bootstrap each prediction model's AUUC differences versus response and random baselines."""
    names = list(predictions)
    rng = np.random.default_rng(seed)
    diffs = {m: {"vs_plain_response": [], "vs_random": []} for m in names}
    for _ in range(boot):
        ix = rng.integers(0, len(y), len(y))
        auucs = {
            m: curve(np.asarray(y)[ix], np.asarray(t)[ix], np.asarray(s)[ix])[2]
            for m, s in predictions.items()
        }
        for m in names:
            diffs[m]["vs_plain_response"].append(auucs[m] - auucs["plain_response"])
            diffs[m]["vs_random"].append(auucs[m] - auucs["random"])
    result = {}
    for m, families in diffs.items():
        result[m] = {}
        for label, values in families.items():
            a = np.asarray(values)
            lo, hi = np.quantile(a, [0.025, 0.975])
            result[m][label] = {
                "mean_difference": float(a.mean()),
                "ci_95": [float(lo), float(hi)],
                "ci_excludes_zero": bool(lo > 0 or hi < 0),
            }
    return result


def paired_difference(y, t, score_a, score_b, boot=200, seed=42):
    """Bootstrap the AUUC difference between two score arrays and return its interval summary."""
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(boot):
        ix = rng.integers(0, len(y), len(y))
        values.append(
            curve(np.asarray(y)[ix], np.asarray(t)[ix], np.asarray(score_a)[ix])[2]
            - curve(np.asarray(y)[ix], np.asarray(t)[ix], np.asarray(score_b)[ix])[2]
        )
    a = np.asarray(values)
    lo, hi = np.quantile(a, [0.025, 0.975])
    return {
        "mean_difference": float(a.mean()),
        "ci_95": [float(lo), float(hi)],
        "ci_excludes_zero": bool(lo > 0 or hi < 0),
    }


def _split(X, t, y, seed):
    """Split feature, treatment, and outcome arrays into stratified train, validation, and test."""
    Xwork, Xte, twork, tte, ywork, yte = train_test_split(
        X, t, y, test_size=0.2, random_state=seed, stratify=t * 2 + y
    )
    Xtr, Xval, ttr, tval, ytr, yval = train_test_split(
        Xwork, twork, ywork, test_size=0.25, random_state=seed + 1, stratify=twork * 2 + ywork
    )
    return Xtr, Xval, Xte, ttr, tval, tte, ytr, yval, yte


def run(seed=42):
    """Run the configured uplift analysis with seed and return model metrics and comparisons."""
    from .data import load, fetch

    df = load(fetch())
    cfg = yaml.safe_load(Path("config.yaml").read_text())
    features = [f"f{i}" for i in range(12)]
    n = min(len(df), int(cfg["uplift_sample_size"]))
    df = df.sample(n, random_state=seed)
    X = df[features].to_numpy("float32")
    t = df.treatment.to_numpy("int8")
    y = df.conversion.to_numpy("int8")
    Xtr, Xval, Xte, ttr, tval, tte, ytr, yval, yte = _split(X, t, y, seed)
    preds = learners(Xtr, ttr, ytr, Xval, tval, yval, Xte, seed)
    rng = np.random.default_rng(seed)
    preds["random"] = rng.random(len(yte))
    results = {
        m: evaluate(
            yte, tte, p, int(cfg["bootstrap_resamples"]), seed, float(cfg["cost_per_treated_user"])
        )
        for m, p in preds.items()
    }
    results["random"]["analytic_expected_share_note"] = (
        "Expected incremental share captured by random targeting is k% for top k%; "
        "the reported value is the seeded test-set realization."
    )
    Xtr2, Xval2, Xte2, ttr2, tval2, tte2, ytr2, yval2, yte2 = _split(X, t, y, 123)
    p2 = learners(Xtr2, ttr2, ytr2, Xval2, tval2, yval2, Xte2, 123)
    for m, p in p2.items():
        results[m]["second_seed_auuc"] = evaluate(yte2, tte2, p, 0, 123)["auuc"]
    comparisons = paired_bootstrap(
        yte, tte, {**preds, "random": preds["random"]}, int(cfg["bootstrap_resamples"]), seed
    )
    model_names = list(results)
    best = max(model_names, key=lambda m: results[m]["auuc"])
    tied = False
    for other in model_names:
        if (
            other != best
            and not paired_difference(
                yte, tte, preds[best], preds[other], int(cfg["bootstrap_resamples"]), seed
            )["ci_excludes_zero"]
        ):
            tied = True
    visit_results = {}
    yv = df.visit.to_numpy("int8")
    a, b, c, d, e, f, g, h, i = _split(X, t, yv, seed)
    pv = learners(a, d, g, b, e, h, c, seed)
    pv["random"] = np.random.default_rng(seed + 1).random(len(i))
    visit_results = {
        m: evaluate(
            i, f, p, int(cfg["bootstrap_resamples"]), seed, float(cfg["cost_per_treated_user"])
        )
        for m, p in pv.items()
    }
    visit_comparisons = paired_bootstrap(i, f, pv, int(cfg["bootstrap_resamples"]), seed)
    return {
        "sampling": {
            "rows_used": n,
            "seed": seed,
            "split": "60/20/20 train/validation/test, stratified on treatment x conversion",
            "features": features,
        },
        "models": results,
        "paired_bootstrap_comparisons": comparisons,
        "visit_target_models": visit_results,
        "visit_paired_bootstrap_comparisons": visit_comparisons,
        "best_model": best + (" (statistically tied)" if tied else ""),
        "best_model_statistically_tied": tied,
        "auuc_definition": (
            "AUUC is the trapezoidal area under cumulative incremental conversions per "
            "test-user fraction; it is not oracle-normalized. Random is seeded and evaluated "
            "identically; its expected top-k share is k%."
        ),
    }


if __name__ == "__main__":
    p = Path("results/metrics.json")
    d = json.loads(p.read_text())
    d["uplift"] = run()
    p.write_text(json.dumps(d, indent=2, allow_nan=False))
    print(json.dumps(d["uplift"], indent=2))
