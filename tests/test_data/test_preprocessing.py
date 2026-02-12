"""Tests for data preprocessing pipeline."""

import numpy as np
import pandas as pd
import pytest

from src.data.preprocessing import (
    NormalizationParams,
    clean_data,
    create_sliding_windows,
    denormalize,
    find_continuous_segments,
    load_raw_data,
    normalize,
    temporal_train_val_test_split,
)


class TestLoadRawData:
    def test_loads_valid_csv(self, sample_csv_path):
        df = load_raw_data(sample_csv_path)
        assert "aggregate" in df.columns
        assert "refrigerator" in df.columns
        assert df.index.name == "datetime"
        assert len(df) == 5000

    def test_raises_on_missing_file(self):
        with pytest.raises(FileNotFoundError):
            load_raw_data("nonexistent.csv")

    def test_raises_on_missing_time_column(self, tmp_path):
        path = tmp_path / "bad.csv"
        pd.DataFrame({"power": [1, 2, 3]}).to_csv(path, index=False)
        with pytest.raises(ValueError, match="time"):
            load_raw_data(str(path))

    def test_aggregate_is_sum_of_appliances(self, sample_csv_path):
        df = load_raw_data(sample_csv_path)
        appliance_cols = [c for c in df.columns if c not in ("time", "aggregate")]
        expected = df[appliance_cols].sum(axis=1)
        np.testing.assert_array_equal(df["aggregate"].values, expected.values)


class TestCleanData:
    def test_clips_negative_values(self):
        df = pd.DataFrame({"power": [-10, 0, 100, 200], "time": [1, 2, 3, 4]})
        cleaned = clean_data(df, clip_negative=True)
        assert cleaned["power"].min() >= 0

    def test_caps_outliers(self):
        np.random.seed(42)
        vals = np.concatenate([np.zeros(99), [10000]])
        df = pd.DataFrame({"power": vals, "time": range(100)})
        cleaned = clean_data(df, outlier_percentile=99.0)
        assert cleaned["power"].max() < 10000

    def test_preserves_shape(self, sample_csv_path):
        df = load_raw_data(sample_csv_path)
        cleaned = clean_data(df)
        assert cleaned.shape == df.shape


class TestNormalization:
    def test_zscore_produces_zero_mean(self, sample_csv_path):
        df = load_raw_data(sample_csv_path)
        df_norm, params = normalize(df, ["aggregate"], method="zscore")
        assert abs(df_norm["aggregate"].mean()) < 0.01

    def test_minmax_produces_01_range(self, sample_csv_path):
        df = load_raw_data(sample_csv_path)
        df_norm, params = normalize(df, ["aggregate"], method="minmax")
        assert df_norm["aggregate"].min() >= -0.01
        assert df_norm["aggregate"].max() <= 1.01

    def test_denormalize_inverts_zscore(self, sample_csv_path):
        df = load_raw_data(sample_csv_path)
        original = df["aggregate"].values.copy()
        df_norm, params = normalize(df, ["aggregate"], method="zscore")
        recovered = denormalize(df_norm["aggregate"].values, "aggregate", params)
        np.testing.assert_allclose(recovered, original, atol=1e-5)

    def test_denormalize_inverts_minmax(self, sample_csv_path):
        df = load_raw_data(sample_csv_path)
        original = df["aggregate"].values.copy()
        df_norm, params = normalize(df, ["aggregate"], method="minmax")
        recovered = denormalize(df_norm["aggregate"].values, "aggregate", params)
        np.testing.assert_allclose(recovered, original, atol=1e-5)

    def test_apply_precomputed_params(self, sample_csv_path):
        df = load_raw_data(sample_csv_path)
        _, params = normalize(df, ["aggregate"], method="zscore")
        # Apply same params to new data
        df2 = df.copy()
        df2_norm, params2 = normalize(df2, ["aggregate"], params=params)
        assert params2 is params


class TestContinuousSegments:
    def test_single_segment_when_no_gaps(self):
        df = pd.DataFrame(
            {"time": np.arange(0, 100, 18)},
            index=pd.date_range("2011-01-01", periods=len(np.arange(0, 100, 18)), freq="18s"),
        )
        segments = find_continuous_segments(df, max_gap_seconds=30)
        assert len(segments) == 1

    def test_splits_on_large_gap(self):
        times = np.array([0, 18, 36, 54, 1000, 1018, 1036])
        df = pd.DataFrame(
            {"time": times},
            index=pd.to_datetime(times, unit="s"),
        )
        segments = find_continuous_segments(df, max_gap_seconds=120)
        assert len(segments) == 2

    def test_empty_dataframe(self):
        df = pd.DataFrame({"time": []}, index=pd.DatetimeIndex([]))
        segments = find_continuous_segments(df)
        assert len(segments) == 0


class TestSlidingWindows:
    def test_output_shapes(self):
        agg = np.random.randn(1000)
        tgt = np.random.randn(1000)
        X, y = create_sliding_windows(agg, tgt, window_size=599)
        assert X.shape == (402, 599)
        assert y.shape == (402,)

    def test_midpoint_target(self):
        agg = np.arange(100, dtype=float)
        tgt = np.arange(100, dtype=float) * 2
        X, y = create_sliding_windows(agg, tgt, window_size=11)
        # Midpoint of window_size=11 is index 5
        assert y[0] == tgt[5]
        assert y[1] == tgt[6]

    def test_too_short_signal(self):
        agg = np.random.randn(50)
        tgt = np.random.randn(50)
        X, y = create_sliding_windows(agg, tgt, window_size=599)
        assert len(X) == 0
        assert len(y) == 0

    def test_window_content(self):
        agg = np.arange(20, dtype=float)
        tgt = np.zeros(20)
        X, y = create_sliding_windows(agg, tgt, window_size=5)
        np.testing.assert_array_equal(X[0], [0, 1, 2, 3, 4])
        np.testing.assert_array_equal(X[1], [1, 2, 3, 4, 5])


class TestTemporalSplit:
    def test_split_sizes(self):
        X = np.random.randn(1000, 599)
        y = np.random.randn(1000)
        (X_tr, y_tr), (X_val, y_val), (X_te, y_te) = temporal_train_val_test_split(
            X, y, train_ratio=0.7, val_ratio=0.15
        )
        assert len(X_tr) == 700
        assert len(X_val) == 150
        assert len(X_te) == 150
        assert len(X_tr) + len(X_val) + len(X_te) == 1000

    def test_no_temporal_leakage(self):
        # Sequential indices should be preserved
        X = np.arange(100).reshape(-1, 1)
        y = np.arange(100, dtype=float)
        (X_tr, _), (X_val, _), (X_te, _) = temporal_train_val_test_split(
            X, y, train_ratio=0.7, val_ratio=0.15
        )
        assert X_tr[-1, 0] < X_val[0, 0]
        assert X_val[-1, 0] < X_te[0, 0]
