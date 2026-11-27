import numpy as np
import pandas as pd

from src.data import LowExpressionFilter, cpm, log_cpm


def _toy():
    return pd.DataFrame({"a": [100, 0, 50], "b": [900, 1000, 950], "c": [0, 0, 1]},
                        index=["s1", "s2", "s3"])


def test_cpm_rows_sum_to_million():
    np.testing.assert_allclose(cpm(_toy()).sum(axis=1), 1e6)


def test_log_cpm_is_per_sample():
    full = log_cpm(_toy())
    single = log_cpm(_toy().iloc[[0]])
    pd.testing.assert_frame_equal(full.iloc[[0]], single)


def test_lowexpr_filter_fits_on_train_only():
    lc = log_cpm(_toy())
    f = LowExpressionFilter(min_cpm=1.0, min_frac=0.5).fit(lc.iloc[:2])
    # 'a' expressed in 1/2 train samples, 'b' in 2/2, 'c' in 0/2
    assert list(f.genes_) == ["a", "b"]
    assert list(f.transform(lc).columns) == ["a", "b"]
