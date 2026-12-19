import numpy as np
from src.uplift import curve, evaluate


def reference_curve(y, t, score):
    """Compute the reference uplift curve and AUUC from outcome, treatment, and score arrays."""
    order = np.argsort(-score, kind="mergesort")
    y = y[order]
    t = t[order]
    out = []
    yt = yc = nt = nc = 0
    for yy, tt in zip(y, t):
        if tt:
            nt += 1
            yt += yy
        else:
            nc += 1
            yc += yy
        out.append((yt / max(nt, 1) - yc / max(nc, 1)) * (nt + nc))
    x = np.arange(1, len(y) + 1) / len(y)
    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return x, np.asarray(out), trapz(out, x) / len(y)


def test_vectorized_curve_matches_reference_loop():
    """Verify the vectorized uplift curve matches the loop-based reference implementation."""
    y = np.array([1, 0, 1, 0, 0, 1])
    t = np.array([1, 0, 0, 1, 1, 0])
    score = np.array([0.2, 0.9, 0.7, 0.8, 0.1, 0.5])
    got = curve(y, t, score)
    want = reference_curve(y, t, score)
    assert np.allclose(got[0], want[0])
    assert np.allclose(got[1], want[1])
    assert np.isclose(got[2], want[2])


def test_uplift_at_k_and_share_are_slice_rates():
    """Verify top-k uplift and incremental share use rates from the selected slice."""
    y = np.array([1, 0, 0, 0, 1, 0, 0, 0])
    t = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    score = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2])
    out = evaluate(y, t, score, boot=0)
    top = out["uplift_at_top_k"]["50"]
    assert top["n_treated"] == 2 and top["n_control"] == 2
    assert np.isclose(top["treated_rate"], 0.5)
    assert np.isclose(top["control_rate"], 0.0)
    assert np.isclose(top["uplift"], 0.5)
    assert np.isclose(out["incremental_share_vs_random"]["50"], 0.5)
