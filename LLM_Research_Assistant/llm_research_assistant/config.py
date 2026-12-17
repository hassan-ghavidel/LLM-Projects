from pathlib import Path

PROJECT_DIR = Path("/content/drive/MyDrive/LLM_Research_Assistant")

PAPERS_DIR = PROJECT_DIR / "papers"
DATA_DIR = PROJECT_DIR / "data"
VECTOR_DB_DIR = PROJECT_DIR / "vector_db"
OUTPUTS_DIR = PROJECT_DIR / "outputs"

PACKAGE_DIR = PROJECT_DIR / "llm_research_assistant"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

LLM_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

TOP_K = 4
