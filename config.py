
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent

DOCUMENTS_DIR = BASE_DIR / "documents"
OUTPUTS_DIR = BASE_DIR / "outputs"
CHROMA_DIR = BASE_DIR / "chroma_db"

# Chunking configuration
CHUNK_SIZE = 350
CHUNK_OVERLAP = 50

# Embedding model
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

# Vector database configuration
COLLECTION_NAME = "rag_documents"

# Retrieval configuration
TOP_K = 5

# Standard refusal response
REFUSAL_MESSAGE = (
    "I cannot answer this based on the provided documents."
)

# LLM configuration
LLM_MODEL = "llama3:latest"
OLLAMA_URL = "http://localhost:11434/api/chat"
TEMPERATURE = 0.0
LLM_TIMEOUT = 180
