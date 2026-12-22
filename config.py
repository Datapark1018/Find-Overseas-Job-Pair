from dotenv import load_dotenv
import os
from pathlib import Path

load_dotenv()

ROOT_DIR = Path(__file__).parent
API_KEY = os.getenv("API_KEY")
OLLAMA_LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL")