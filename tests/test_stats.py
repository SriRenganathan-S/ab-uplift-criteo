from src.stats import two_prop_ztest,diff_ci,srm,benjamini_hochberg
def test_ztest(): assert two_prop_ztest(50,1000,25,1000)["absolute_lift"]==.025
def test_ci_contains_estimate():
 r=diff_ci(50,1000,25,1000); assert r["lower"]<r["estimate"]<r["upper"]
def test_srm_design_ratio(): assert srm(850,150,.85)["p_value"]>0.99
def test_bh_monotonic_and_bounded():
 r=benjamini_hochberg([.01,.04,.2]); assert all(0<=x["adjusted_p_value"]<=1 for x in r)

