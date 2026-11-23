from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "QuantPilot AI"
    database_url: str = "sqlite:///./data/quantpilot.db"
    data_start_date: str = "20250101"
    data_end_date: str | None = None
    akshare_adjust: str = "qfq"
    min_history_days: int = 60
    joinquant_username: str | None = None
    joinquant_password: str | None = None
    tushare_token: str | None = None

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


settings = Settings()
