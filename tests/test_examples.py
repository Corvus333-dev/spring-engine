import pandas as pd
import pytest

from spring_engine.data.transform import compose_examples

@pytest.fixture
def sample_labels() -> pd.DataFrame:
    return pd.DataFrame({
        'cell_id': [1, 1, 2],
        'onset_date': pd.to_datetime(['2023-12-21', '2025-01-28', '2025-06-05']),
        'sin_doy': [-0.188232, 0.448229, 0.455907],
        'cos_doy': [0.982124, 0.893919, -0.890028]
    })

@pytest.fixture
def sample_features() -> pd.DataFrame:
    return pd.DataFrame({
        'cell_id': [1, 1, 1, 1, 2, 2],
        'year': [2023, 2024, 2024, 2025, 2024, 2025],
        'month': [12, 1, 12, 1, 12, 1],
        'ppt_sum': [84.6, 51.8, 91.2, 32.3, 155.7, 172.2],
        'tmax_mean': [13.4, 7.9, 11.5, 4.2, 22.6, 27.4],
        'tmin_mean': [-0.8, -2.4, -3.1, -5.8, 4.5, 6.5],
        'chill_sum': [11.2, 16.4, 14.9, 21.7, 4.2, 0.7],
        'gdd_sum': [46.8, 12.6, 23.2, 0.3, 194.6, 349.2]
    })

def test_label_retention(sample_labels: pd.DataFrame, sample_features: pd.DataFrame):
    examples = compose_examples(sample_labels, sample_features, issue_month=1, max_lag=1, max_lead=1)

    pd.testing.assert_frame_equal(
        examples[sample_labels.columns],
        sample_labels
    )

def test_feature_lag(sample_labels: pd.DataFrame, sample_features: pd.DataFrame):
    examples = compose_examples(sample_labels, sample_features, issue_month=2, max_lag=2, max_lead=0)

    expected = pd.DataFrame({
        'ppt_sum_dec': [84.6, 91.2, 155.7],  'ppt_sum_jan': [51.8, 32.3, 172.2],
        'tmax_mean_dec': [13.4, 11.5, 22.6], 'tmax_mean_jan': [7.9, 4.2, 27.4],
        'tmin_mean_dec': [-0.8, -3.1, 4.5],  'tmin_mean_jan': [-2.4, -5.8, 6.5],
        'chill_sum_dec': [11.2, 14.9, 4.2],  'chill_sum_jan': [16.4, 21.7, 0.7],
        'gdd_sum_dec': [46.8, 23.2, 194.6],  'gdd_sum_jan': [12.6, 0.3, 349.2]
    })

    pd.testing.assert_frame_equal(
        examples[expected.columns],
        expected
    )

def test_feature_lead(sample_labels: pd.DataFrame, sample_features: pd.DataFrame):
    examples = compose_examples(sample_labels, sample_features, issue_month=12, max_lag=0, max_lead=2)

    expected = pd.DataFrame({
        'ppt_sum_dec_norm': [87.9, 87.9, 155.7], 'ppt_sum_jan_norm': [42.05, 42.05, 172.2],
        'tmax_mean_dec_norm': [12.45, 12.45, 22.6], 'tmax_mean_jan_norm': [6.05, 6.05, 27.4],
        'tmin_mean_dec_norm': [-1.95, -1.95, 4.5], 'tmin_mean_jan_norm': [-4.1, -4.1, 6.5],
        'chill_sum_dec_norm': [13.05, 13.05, 4.2], 'chill_sum_jan_norm': [19.05, 19.05, 0.7],
        'gdd_sum_dec_norm': [35.0, 35.0, 194.6], 'gdd_sum_jan_norm': [6.45, 6.45, 349.2]
    })

    pd.testing.assert_frame_equal(
        examples[expected.columns],
        expected
    )

def test_cycle_year(sample_labels: pd.DataFrame, sample_features: pd.DataFrame):
    examples = compose_examples(sample_labels, sample_features, issue_month=2, max_lag=2, max_lead=0)
    assert examples['cycle_year'].tolist() == [2024, 2025, 2025]

def test_forecastable_flag(sample_labels: pd.DataFrame, sample_features: pd.DataFrame):
    examples = compose_examples(sample_labels, sample_features, issue_month=2, max_lag=2, max_lead=0)
    assert examples['is_forecastable'].tolist() == [False, False, True]