import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

SILICONFLOW_API_KEY = os.getenv("SILICONFLOW_API_KEY")
SILICONFLOW_BASE_URL = "https://api.siliconflow.cn/v1"

LLM_MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"
VLM_MODEL = "Qwen/Qwen3-VL-32B-Instruct"
EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-4B"
EMBEDDING_DIM = 2560
RERANKER_MODEL = "Qwen/Qwen3-Reranker-4B"

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "papers"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

TOP_K_RETRIEVE = 10
TOP_K_RERANK = 3

CRITIC_THRESHOLD = 7.0
MAX_RETRY = 2
LLM_TEMPERATURE = 0.3

UPLOAD_DIR = "./uploads"
OUTPUT_DIR = "./outputs"
IMAGE_SAVE_DIR = "./images"

# 并行VLM处理线程数
VLM_PARALLEL_WORKERS = 6

# 图片过滤参数
IMAGE_MIN_BYTES = 8000      # 最小字节数
IMAGE_MIN_AREA = 50000      # 最小像素面积（宽x高）
IMAGE_MAX_RATIO = 8         # 最大宽高比（过滤细长分割线）