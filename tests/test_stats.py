import numpy as np
from scipy.stats import norm
from statsmodels.stats.proportion import proportions_ztest
from statsmodels.stats.multitest import multipletests
from src.stats import two_prop_ztest, diff_ci, srm, benjamini_hochberg, closed_form_mde


def test_ztest_matches_statsmodels():
    """Verify the two-proportion z-test matches statsmodels for the same counts."""
    ours = two_prop_ztest(50, 1000, 25, 1000)
    z, p = proportions_ztest([50, 25], [1000, 1000])
    assert np.isclose(ours["z"], z)
    assert np.isclose(ours["p_value"], p)


def test_ci_matches_hand_calculation():
    """Verify the rate-difference confidence interval matches its hand calculation."""
    r = diff_ci(50, 1000, 25, 1000)
    d = 0.05 - 0.025
    se = np.sqrt(0.05 * 0.95 / 1000 + 0.025 * 0.975 / 1000)
    z = norm.ppf(0.975)
    assert np.isclose(r["estimate"], d)
    assert np.isclose(r["lower"], d - z * se)
    assert np.isclose(r["upper"], d + z * se)


def test_srm_flags_wrong_ratio_and_passes_exact_ratio():
    """Verify SRM rejects the wrong allocation and accepts the expected allocation."""
    assert srm(500, 500, 0.85)["p_value"] < 0.001
    assert srm(850, 150, 0.85)["p_value"] > 0.99


def test_bh_matches_statsmodels():
    """Verify Benjamini-Hochberg adjusted p-values and decisions match statsmodels."""
    p = np.array([0.01, 0.04, 0.2, 0.001])
    reject, q, _, _ = multipletests(p, method="fdr_bh")
    ours = benjamini_hochberg(p)
    assert np.allclose([x["adjusted_p_value"] for x in ours], q)
    assert [x["reject_fdr_05"] for x in ours] == list(reject)


def test_closed_form_mde_matches_hand_calculation():
    """Verify the closed-form MDE matches the corresponding normal-approximation calculation."""
    pc = 0.02
    nt = 10000
    nc = 2500
    alpha = 0.05
    power = 0.8
    expected = (norm.ppf(1 - alpha / 2) + norm.ppf(power)) * np.sqrt(
        pc * (1 - pc) * (1 / nt + 1 / nc)
    )
    assert np.isclose(closed_form_mde(pc, nt, nc, alpha, power), expected)
