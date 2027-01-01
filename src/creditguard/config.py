"""Environment-driven application settings for CreditGuard."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed, non-secret runtime configuration loaded from env vars or .env."""

    model_config = SettingsConfigDict(
        env_prefix="CREDITGUARD_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: str = Field(default="development")
    log_level: str = Field(default="INFO")

    # Local storage paths (Git-ignored runtime artifacts)
    data_dir: Path = Field(default=Path("data"))
    ulb_dataset_path: Path = Field(default=Path("data/raw/creditcard.csv"))
    model_dir: Path = Field(default=Path("models"))
    reports_dir: Path = Field(default=Path("reports"))
    db_path: Path = Field(default=Path("data/creditguard.db"))

    # API settings
    api_host: str = Field(default="127.0.0.1")
    api_port: int = Field(default=8000, ge=1, le=65535)
    cors_origins: str = Field(default="http://localhost:5173,http://127.0.0.1:5173")

    # Documented composite triage score weights (Day 4: 0.70 RF / 0.30 Isolation Forest)
    weight_rf: float = Field(default=0.70, ge=0.0, le=1.0)
    weight_iso: float = Field(default=0.30, ge=0.0, le=1.0)

    # Configurable risk-band thresholds on the 0-100 triage score scale
    medium_risk_threshold: float = Field(default=30.0, gt=0.0, lt=100.0)
    high_risk_threshold: float = Field(default=60.0, gt=0.0, lt=100.0)

    # Saved Day 3 & Day 4 artifact filenames under model_dir
    supervised_artifact_filename: str = Field(
        default="supervised_v1.0.0_random_forest_original.joblib"
    )
    risk_artifact_filename: str = Field(default="risk_engine_v1.0.0_isolation_forest.joblib")

    # Chronological time-aware split ratios (must sum to 1.0)
    train_ratio: float = Field(default=0.70, gt=0.0, lt=1.0)
    val_ratio: float = Field(default=0.15, gt=0.0, lt=1.0)
    test_ratio: float = Field(default=0.15, gt=0.0, lt=1.0)

    @property
    def cors_origins_list(self) -> list[str]:
        """Parse comma-separated CORS origins cleanly."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def supervised_artifact_path(self) -> Path:
        """Resolved path to the preserved Day 3 Random Forest artifact."""
        return self.model_dir / self.supervised_artifact_filename

    @property
    def risk_artifact_path(self) -> Path:
        """Resolved path to the Day 4 Isolation Forest risk-engine artifact."""
        return self.model_dir / self.risk_artifact_filename

    @model_validator(mode="after")
    def validate_sums(self) -> "Settings":
        """Ensure weights, risk-band ordering, and split ratios are valid."""
        weight_sum = self.weight_rf + self.weight_iso
        if abs(weight_sum - 1.0) > 1e-6:
            raise ValueError(
                f"Composite triage weights must sum to 1.0 (got {weight_sum:.6f})."
            )

        if self.medium_risk_threshold >= self.high_risk_threshold:
            raise ValueError(
                "Risk band thresholds must satisfy medium_risk_threshold < high_risk_threshold."
            )

        ratio_sum = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(ratio_sum - 1.0) > 1e-6:
            raise ValueError(
                f"Chronological split ratios must sum to 1.0 (got {ratio_sum:.6f})."
            )

        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings instance."""
    return Settings()
