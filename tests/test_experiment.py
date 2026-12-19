import pytest

from src.experiment import check_segment_treatment_shares


def test_segment_treatment_share_sanity_check():
    """Verify segment treatment shares within tolerance pass and an outlier raises ValueError."""
    segments = [
        {"feature": "f0", "bin_label": "[0, 1]", "treatment_share": 0.505},
    ]
    check_segment_treatment_shares(segments, overall_share=0.5)

    segments[0]["treatment_share"] = 0.511
    with pytest.raises(ValueError, match="more than 1.00%"):
        check_segment_treatment_shares(segments, overall_share=0.5)
