"""Unit tests for CreditGuard environment configuration."""

import pytest
from pydantic import ValidationError

from creditguard.config import Settings


def test_default_settings_sum_to_one() -> None:
    settings = Settings()
    assert settings.weight_rf == pytest.approx(0.70)
    assert settings.weight_iso == pytest.approx(0.30)
    assert not hasattr(settings, "weight_lr")
    assert settings.weight_rf + settings.weight_iso == pytest.approx(1.0)
    assert settings.medium_risk_threshold == pytest.approx(30.0)
    assert settings.high_risk_threshold == pytest.approx(60.0)
    assert settings.train_ratio + settings.val_ratio + settings.test_ratio == pytest.approx(1.0)
    assert "http://localhost:5173" in settings.cors_origins_list


def test_rejects_weights_not_summing_to_one() -> None:
    with pytest.raises(ValidationError, match="weights must sum to 1.0"):
        Settings(weight_rf=0.6, weight_iso=0.6)


def test_rejects_invalid_risk_band_thresholds() -> None:
    with pytest.raises(ValidationError, match="medium_risk_threshold < high_risk_threshold"):
        Settings(medium_risk_threshold=60.0, high_risk_threshold=60.0)
    with pytest.raises(ValidationError, match="medium_risk_threshold < high_risk_threshold"):
        Settings(medium_risk_threshold=70.0, high_risk_threshold=40.0)


def test_rejects_split_ratios_not_summing_to_one() -> None:
    with pytest.raises(ValidationError, match="split ratios must sum to 1.0"):
        Settings(train_ratio=0.6, val_ratio=0.2, test_ratio=0.1)
