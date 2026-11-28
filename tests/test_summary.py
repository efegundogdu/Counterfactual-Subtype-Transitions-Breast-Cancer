import pytest

from src import config as C


def test_table1_shape_and_ranges():
    needed = [C.ROOT / "results" / "metabric" / "tables" / "classification_metrics.csv",
              C.DATA / "processed_metabric" / "cf_cache"]
    if not all(p.exists() for p in needed):
        pytest.skip("METABRIC results not available")
    from src.summary import build

    t = build()
    assert len(t) == 2 * len(C.FEATURE_SETS) * 4            # datasets x sets x models
    assert t["macro_f1"].between(0.5, 1).all()
    cf = t.dropna(subset=["cf_validity"])
    assert cf["cf_validity"].between(0, 1).all()
    assert (t.loc[t.model.str.startswith("Random"), "cf_validity"].isna()).all()
