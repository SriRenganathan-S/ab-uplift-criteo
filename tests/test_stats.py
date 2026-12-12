import numpy as np
from scipy.stats import norm, chisquare
from statsmodels.stats.proportion import proportions_ztest
from statsmodels.stats.multitest import multipletests
from src.stats import two_prop_ztest, diff_ci, srm, benjamini_hochberg, closed_form_mde

def test_ztest_matches_statsmodels():
    ours = two_prop_ztest(50, 1000, 25, 1000)
    z, p = proportions_ztest([50, 25], [1000, 1000])
    assert np.isclose(ours["z"], z)
    assert np.isclose(ours["p_value"], p)

def test_ci_matches_hand_calculation():
    r = diff_ci(50, 1000, 25, 1000)
    d = .05 - .025
    se = np.sqrt(.05*.95/1000 + .025*.975/1000)
    z = norm.ppf(.975)
    assert np.isclose(r["estimate"], d)
    assert np.isclose(r["lower"], d-z*se)
    assert np.isclose(r["upper"], d+z*se)

def test_srm_flags_wrong_ratio_and_passes_exact_ratio():
    assert srm(500, 500, .85)["p_value"] < .001
    assert srm(850, 150, .85)["p_value"] > .99

def test_bh_matches_statsmodels():
    p = np.array([.01, .04, .2, .001])
    reject, q, _, _ = multipletests(p, method="fdr_bh")
    ours = benjamini_hochberg(p)
    assert np.allclose([x["adjusted_p_value"] for x in ours], q)
    assert [x["reject_fdr_05"] for x in ours] == list(reject)

def test_closed_form_mde_matches_hand_calculation():
    pc=.02; nt=10000; nc=2500; alpha=.05; power=.8
    expected=(norm.ppf(1-alpha/2)+norm.ppf(power))*np.sqrt(pc*(1-pc)*(1/nt+1/nc))
    assert np.isclose(closed_form_mde(pc,nt,nc,alpha,power),expected)
