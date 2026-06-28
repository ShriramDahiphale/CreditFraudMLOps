import pytest

from src.config import FEATURE_COLUMNS
from src.features import coerce_feature_frame


def test_coerce_feature_frame_accepts_complete_payload():
    payload = {column: 1.0 for column in FEATURE_COLUMNS}

    frame = coerce_feature_frame(payload)

    assert list(frame.columns) == FEATURE_COLUMNS
    assert frame.shape == (1, len(FEATURE_COLUMNS))


def test_coerce_feature_frame_rejects_missing_features():
    payload = {column: 1.0 for column in FEATURE_COLUMNS}
    payload.pop("Amount")

    with pytest.raises(ValueError, match="Missing required features"):
        coerce_feature_frame(payload)

