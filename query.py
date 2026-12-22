"""
命令行问答脚本：加载 Chroma 向量库 → 检索 top3 → DeepSeek 生成带出处的回答

运行方式（项目根目录，虚拟环境激活后）：
    python scripts/query.py
然后直接输入问题，回车得到回答；输入 q 退出。
"""

import os
import sys

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from dotenv import load_dotenv

load_dotenv()

import chromadb
from llama_index.core import Settings, VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai_like import OpenAILike
from llama_index.vector_stores.chroma import ChromaVectorStore

PERSIST_DIR = "chroma_db"
COLLECTION_NAME = "tnr_knowledge"

# 拒答阈值：检索最高相关度低于它时，判定知识库未覆盖，直接拒答（不调用 LLM，省钱且稳定）
REJECT_THRESHOLD = 0.35
REFUSAL_TEXT = "该问题超出知识库范围，建议咨询当地救助组织。"

SYSTEM_PROMPT = (
    "你是流浪猫救助知识助手。仅依据提供的资料回答用户问题；"
    "如果提供的资料不足以回答，直接回答「该问题超出知识库范围，建议咨询当地救助组织」，禁止编造。"
)


def main():
    if not os.path.isdir(PERSIST_DIR):
        print("[X] 找不到 chroma_db/，请先运行 python scripts/ingest.py 入库")
        sys.exit(1)

    print("加载本地 Embedding 模型...")
    model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "bge-small-zh-v1.5")
    Settings.embed_model = HuggingFaceEmbedding(model_name=model_path)
    Settings.llm = OpenAILike(
        model="deepseek-chat",
        api_base="https://api.deepseek.com",
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        is_chat_model=True,
        system_prompt=SYSTEM_PROMPT,
    )

    db = chromadb.PersistentClient(path=PERSIST_DIR)
    collection = db.get_or_create_collection(COLLECTION_NAME)
    if collection.count() == 0:
        print("[X] 向量库是空的，请先运行 python scripts/ingest.py")
        sys.exit(1)

    vector_store = ChromaVectorStore(chroma_collection=collection)
    index = VectorStoreIndex.from_vector_store(vector_store)
    query_engine = index.as_query_engine(similarity_top_k=3, response_mode="compact")

    print(f"[OK] 知识库就绪（{collection.count()} 个片段）。输入问题开始提问，输入 q 退出。")
    print("-" * 50)

    while True:
        try:
            question = input("\n你的问题 > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n再见。")
            break
        if not question:
            continue
        if question.lower() == "q":
            print("再见。")
            break

        try:
            # 先检索，看最高相关度是否达到阈值——低于阈值直接拒答，不浪费 LLM 调用
            retriever = index.as_retriever(similarity_top_k=3)
            nodes = retriever.retrieve(question)
            top_score = nodes[0].score if nodes and nodes[0].score is not None else 0.0

            if top_score < REJECT_THRESHOLD:
                print("-" * 50)
                print(REFUSAL_TEXT)
                print(f"  [低置信度拒答] 最高相关度 {top_score:.2f}，低于阈值 {REJECT_THRESHOLD}，不提供引用")
                print("-" * 50)
                continue

            response = query_engine.query(question)
        except Exception as exc:
            print(f"[X] 调用失败：{exc}")
            continue

        print("-" * 50)
        answer_text = str(response)
        print(answer_text)
        # 若模型判断资料不足而拒答，则不显示引用（拒答与引用不应同时出现）
        if REFUSAL_TEXT.rstrip("。") in answer_text:
            print("  [模型拒答] 资料不足以回答，已省略引用")
        else:
            # 打印引用来源：按文件去重（同文档多片段命中属正常，合并展示保留最高分）
            best_by_file = {}
            for node in getattr(response, "source_nodes", []):
                meta = node.metadata
                source_name = meta.get("file_name", meta.get("file_path", "未知来源"))
                score = node.score if node.score else 0.0
                if source_name not in best_by_file or score > best_by_file[source_name]:
                    best_by_file[source_name] = score
            for i, (source_name, score) in enumerate(
                sorted(best_by_file.items(), key=lambda kv: kv[1], reverse=True), 1
            ):
                print(f"  引用{i}：{source_name}（相关度 {score:.2f}）" if score else f"  引用{i}：{source_name}")
        print("-" * 50)


if __name__ == "__main__":
    main()
