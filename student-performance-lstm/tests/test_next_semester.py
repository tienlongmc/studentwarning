import numpy as np

from src.next_semester import split_columns, fit_preprocessing, build_samples, flat_feature_names, PAD_VALUE
from tests.conftest import ID, SEM, LABEL


def _meta(df):
    seq, static = split_columns(df, ID, SEM, LABEL)
    return fit_preprocessing(df, ID, SEM, LABEL, seq, static), seq, static


def test_static_columns_are_detected(demo_df):
    _, seq, static = _meta(demo_df)
    assert 'Giới tính' in static and 'Năm sinh' in static
    assert 'Điểm TB (hệ 10)' in seq


def test_one_sample_per_known_next_semester(demo_df):
    meta, _, _ = _meta(demo_df)
    s = build_samples(demo_df, meta, for_training=True)
    n_sem = demo_df.groupby(ID).size()
    assert len(s['y']) == int((n_sem - 1).sum())  # a student with T semesters gives T-1 samples


def test_target_is_the_next_semester_label(demo_df):
    """No leakage: the history ends at semester t and the target is the label of t+1."""
    meta, _, _ = _meta(demo_df)
    s = build_samples(demo_df, meta, for_training=True)
    labels = demo_df.set_index([ID, SEM])[LABEL]
    for i in range(0, len(s['y']), 37):
        sid, last = s['ids'][i], s['last_sem'][i]
        assert s['y'][i] == labels[(sid, last + 1)]
        assert s['last_label'][i] == labels[(sid, last)]


def test_left_padding_and_lengths(demo_df):
    meta, _, _ = _meta(demo_df)
    s = build_samples(demo_df, meta, for_training=False)
    for i in range(len(s['ids'])):
        L = s['lengths'][i]
        assert np.all(s['X'][i, -L:, 0] != PAD_VALUE)       # real semesters at the end
        assert np.all(s['X'][i, :-L or None, 0] == PAD_VALUE) if L < s['X'].shape[1] else True


def test_flat_feature_names_match_matrix(demo_df):
    meta, _, _ = _meta(demo_df)
    s = build_samples(demo_df, meta, for_training=False)
    assert len(flat_feature_names(meta)) == s['X_flat'].shape[1]
