"""
文档入库脚本：解析 data/ 下全部 Markdown → 切分 → bge-small-zh 向量化 → 存入 Chroma

运行方式（项目根目录，虚拟环境激活后）：
    python scripts/ingest.py                                    # 默认参数（512/64）
    python scripts/ingest.py --chunk-size 256 --chunk-overlap 32 --db chroma_db_e3a
                                                                    # E3 实验：独立实验库

说明：
- Embedding 模型使用本地 models/bge-small-zh-v1.5（无需联网下载）
- 指定 --db 时写入独立目录，不影响主库；重复运行会清空旧库重建（全量覆盖）
"""

import argparse
import os
import sys

# 国内容量有限，走 hf-mirror 镜像下载模型
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from dotenv import load_dotenv

load_dotenv()

import chromadb
from llama_index.core import SimpleDirectoryReader, Settings, VectorStoreIndex, StorageContext
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

PERSIST_DIR = "chroma_db"
COLLECTION_NAME = "tnr_knowledge"
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=CHUNK_OVERLAP)
    parser.add_argument("--db", type=str, default=PERSIST_DIR, help="向量库持久化目录名")
    args = parser.parse_args()
    # 1. 读取文档
    if not os.path.isdir("data") or not os.listdir("data"):
        print("[X] data/ 目录为空，请先放入救助知识文档（Markdown/TXT）")
        sys.exit(1)

    documents = SimpleDirectoryReader("data").load_data()
    # 元数据只保留文件名：全路径会被模型照抄进【来源】，导致来源命名不一致
    for doc in documents:
        doc.metadata = {
            "file_name": os.path.basename(doc.metadata.get("file_name") or doc.metadata.get("file_path", "未知"))
        }
    print(f"[1/4] 读取到 {len(documents)} 个文档片段源")

    # 2. 切分器与向量模型
    splitter = SentenceSplitter(chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
    print(f"[2/4] 切分参数：chunk={args.chunk_size}, overlap={args.chunk_overlap}")

    print("[3/4] 加载本地 Embedding 模型 models/bge-small-zh-v1.5 ...")
    model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "bge-small-zh-v1.5")
    embed_model = HuggingFaceEmbedding(model_name=model_path)
    Settings.embed_model = embed_model
    Settings.node_parser = splitter

    # 3. 打开（或重建）Chroma 持久化库
    db = chromadb.PersistentClient(path=args.db)
    existing = db.list_collections()
    if any(c.name == COLLECTION_NAME for c in existing):
        print(f"    检测到已有库 {COLLECTION_NAME}，清空重建（保证与 data/ 一致）")
        db.delete_collection(COLLECTION_NAME)
    collection = db.get_or_create_collection(COLLECTION_NAME)
    vector_store = ChromaVectorStore(chroma_collection=collection)

    # 4. 切分、向量化、入库
    print("[4/4] 切分并向量化入库...")
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex.from_documents(documents, storage_context=storage_context, show_progress=True)

    count = collection.count()
    print("-" * 50)
    print(f"[OK] 入库完成：{count} 个知识片段已写入 {args.db}/")
    print(f"[OK] 下一步：python scripts/query.py 试问几个问题")


if __name__ == "__main__":
    main()
