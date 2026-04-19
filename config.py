import os
from dotenv import load_dotenv

load_dotenv()

# Shared model/runtime settings
TEMPERATURE = float(os.getenv("TEMPERATURE", "0"))
MAX_TOKENS_GROQ = int(os.getenv("MAX_TOKENS_GROQ", "3000"))
MAX_TOKENS_OPENROUTER = int(os.getenv("MAX_TOKENS_OPENROUTER", "3000"))
MAX_TOKENS_VALIDATION = int(os.getenv("MAX_TOKENS_VALIDATION", "700"))

# API keys and model names
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
OPENROUTER_API_KEY = (os.getenv("OPENROUTER_API_KEY", "") or os.getenv("OPENROUTER_API_KEY2", "")).strip()
# Keep the legacy name for compatibility with existing imports.
OPENROUTER_API_KEY2 = OPENROUTER_API_KEY

# Keep both names for compatibility with existing scripts
GROQ_MODEL_NAME = os.getenv("GROQ_MODEL_NAME", "")
GROQ_MODEL_NAME2 = os.getenv("GROQ_MODEL_NAME2", GROQ_MODEL_NAME)
OPENROUTER_MODEL_NAME = os.getenv("OPENROUTER_MODEL_NAME", "nvidia/nemotron-nano-12b-v2-vl:free")

# Validation router expected by extraction_and_validation.py
validation_type = os.getenv("VALIDATION_TYPE", "groq").strip().lower()
