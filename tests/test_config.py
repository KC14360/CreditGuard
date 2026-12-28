"""Unit tests for CreditGuard environment configuration."""

import pytest
from pydantic import ValidationError

from creditguard.config import Settings


def test_default_settings_sum_to_one() -> None:
    settings = Settings()
    assert settings.weight_rf + settings.weight_lr + settings.weight_iso == pytest.approx(1.0)
    assert settings.train_ratio + settings.val_ratio + settings.test_ratio == pytest.approx(1.0)
    assert "http://localhost:5173" in settings.cors_origins_list


def test_rejects_weights_not_summing_to_one() -> None:
    with pytest.raises(ValidationError, match="weights must sum to 1.0"):
        Settings(weight_rf=0.5, weight_lr=0.5, weight_iso=0.5)


def test_rejects_split_ratios_not_summing_to_one() -> None:
    with pytest.raises(ValidationError, match="split ratios must sum to 1.0"):
        Settings(train_ratio=0.6, val_ratio=0.2, test_ratio=0.1)
