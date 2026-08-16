import os

# Dummy credentials so app.config.Settings() can be instantiated at import
# time without needing real API keys. No real network calls are made in
# the test suite, so these values are never actually used to authenticate.
os.environ.setdefault("GROQ_API_KEY", "test-groq-key")
os.environ.setdefault("SUPERHERO_API_TOKEN", "test-superhero-token")
