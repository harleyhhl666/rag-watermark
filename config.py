from pathlib import Path

# 项目根目录
ROOT_DIR = Path(__file__).resolve().parent

# 数据目录
DATA_DIR = ROOT_DIR / "data"

# 文件路径
PASSAGE_FILE = DATA_DIR / "passages.json"
EMBED_FILE = DATA_DIR / "passage_embeddings.npy"
INDEX_FILE = DATA_DIR / "faiss.index"