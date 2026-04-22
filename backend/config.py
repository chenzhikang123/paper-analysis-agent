import os
from dotenv import load_dotenv
from pathlib import Path

load_dotenv(Path(__file__).parent / ".env")

# ==================== API配置 ====================
SILICONFLOW_API_KEY = os.getenv("SILICONFLOW_API_KEY")
SILICONFLOW_BASE_URL = "https://api.siliconflow.cn/v1"

# ==================== 模型选型 ====================
LLM_MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"
VLM_MODEL = "Qwen/Qwen3-VL-32B-Instruct"
EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-4B"
EMBEDDING_DIM = 2560
RERANKER_MODEL = "Qwen/Qwen3-Reranker-4B"

# ==================== ChromaDB配置 ====================
CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "papers"

# ==================== 文档切块配置 ====================
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# ==================== 检索配置 ====================
TOP_K_RETRIEVE = 10
TOP_K_RERANK = 3

# ==================== Agent配置 ====================
CRITIC_THRESHOLD = 7.0
MAX_RETRY = 2
LLM_TEMPERATURE = 0.3

# ==================== 路径配置 ====================
UPLOAD_DIR = "uploads"
OUTPUT_DIR = "outputs"