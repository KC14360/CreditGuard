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

    # Documented composite triage score weights (must sum to 1.0)
    weight_rf: float = Field(default=0.50, ge=0.0, le=1.0)
    weight_lr: float = Field(default=0.30, ge=0.0, le=1.0)
    weight_iso: float = Field(default=0.20, ge=0.0, le=1.0)

    # Chronological time-aware split ratios (must sum to 1.0)
    train_ratio: float = Field(default=0.70, gt=0.0, lt=1.0)
    val_ratio: float = Field(default=0.15, gt=0.0, lt=1.0)
    test_ratio: float = Field(default=0.15, gt=0.0, lt=1.0)

    @property
    def cors_origins_list(self) -> list[str]:
        """Parse comma-separated CORS origins cleanly."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @model_validator(mode="after")
    def validate_sums(self) -> "Settings":
        """Ensure composite weights and chronological split ratios each sum to 1.0."""
        weight_sum = self.weight_rf + self.weight_lr + self.weight_iso
        if abs(weight_sum - 1.0) > 1e-6:
            raise ValueError(
                f"Composite triage weights must sum to 1.0 (got {weight_sum:.6f})."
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
