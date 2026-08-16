from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    groq_api_key: str
    groq_model: str = "llama-3.3-70b-versatile"
    superhero_api_token: str
    superhero_api_base_url: str = "https://superheroapi.com/api"


settings = Settings()
