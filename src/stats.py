import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests


def closed_form_mde(control_rate, n_treatment, n_control, alpha=0.05, power=0.80):
    return (stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)) * np.sqrt(
        control_rate * (1 - control_rate) * (1 / n_treatment + 1 / n_control)
    )


def required_treatment_n(control_rate, mde, control_to_treatment_ratio, alpha=0.05, power=0.80):
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return int(
        np.ceil(
            (z * z * control_rate * (1 - control_rate) * (1 + 1 / control_to_treatment_ratio))
            / (mde * mde)
        )
    )


def two_prop_ztest(x_t, n_t, x_c, n_c):
    p_t, p_c = x_t / n_t, x_c / n_c
    pooled = (x_t + x_c) / (n_t + n_c)
    se = np.sqrt(pooled * (1 - pooled) * (1 / n_t + 1 / n_c))
    z = (p_t - p_c) / se
    return {
        "control_rate": p_c,
        "treatment_rate": p_t,
        "absolute_lift": p_t - p_c,
        "relative_lift": (p_t - p_c) / p_c if p_c else np.nan,
        "z": z,
        "p_value": 2 * stats.norm.sf(abs(z)),
    }


def diff_ci(x_t, n_t, x_c, n_c, alpha=0.05):
    d = x_t / n_t - x_c / n_c
    se = np.sqrt((x_t / n_t) * (1 - x_t / n_t) / n_t + (x_c / n_c) * (1 - x_c / n_c) / n_c)
    z = stats.norm.ppf(1 - alpha / 2)
    return {"estimate": d, "lower": d - z * se, "upper": d + z * se}


def srm(observed_t, observed_c, expected_t_share=0.85):
    total = observed_t + observed_c
    expected = np.array([total * expected_t_share, total * (1 - expected_t_share)])
    chi, p = stats.chisquare([observed_t, observed_c], expected)
    return {"chi2": float(chi), "p_value": float(p), "expected_treatment_share": expected_t_share}


def benjamini_hochberg(p_values):
    p = np.asarray(p_values, float)
    reject, q, _, _ = multipletests(p, method="fdr_bh")
    return [
        {"raw_p_value": float(a), "adjusted_p_value": float(b), "reject_fdr_05": bool(c)}
        for a, b, c in zip(p, q, reject)
    ]
