"""
阶段二评估脚本（实验版）：跑 tests/eval_set.json，支持实验变量开关

变量（一次实验只改一个）：
- --prompt v1|v2      ：v1=原始提示词；v2=来源格式统一（只写文件名）
- --cite-threshold X  ：展示层引用过滤阈值（相关度低于 X 的引用不展示；0 = 不过滤）
- --label "..."       ：本次实验标签，写入结果文件

指标：
- hit@3 / 回答准确率 / 引用命中率 / 拒答正确率 / 平均延迟
- 平均展示引用数、引用纯净度（无无关引用题占比，对应 BC-1）
- 来源格式一致率（对应 BC-3）

运行示例：
    python scripts/evaluate.py --label "基线"
    python scripts/evaluate.py --cite-threshold 0.40 --label "E1a"
    python scripts/evaluate.py --prompt v2 --label "E2"
结果追加写入 tests/eval_results.md
"""

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from dotenv import load_dotenv

load_dotenv()

import chromadb
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.schema import QueryBundle
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai_like import OpenAILike
from llama_index.vector_stores.chroma import ChromaVectorStore

PERSIST_DIR = "chroma_db"
COLLECTION_NAME = "tnr_knowledge"
EVAL_SET_PATH = os.path.join("tests", "eval_set.json")
RESULTS_PATH = os.path.join("tests", "eval_results.md")

REJECT_THRESHOLD = 0.35
REFUSAL_TEXT = "该问题超出知识库范围，建议咨询当地救助组织。"
TOP_K = 3
RERANK_RETRIEVAL_K = 8  # E6：重排模式下先放宽检索到 8 个，再由重排模型筛回 top_n

PROMPTS = {
    "v1": (
        "你是流浪猫救助知识助手。仅依据提供的资料回答用户问题，回答末尾用【来源】标注资料出处；"
        "如果提供的资料不足以回答，直接回答「该问题超出知识库范围，建议咨询当地救助组织」，禁止编造。"
    ),
    "v2": (
        "你是流浪猫救助知识助手。仅依据提供的资料回答用户问题；"
        "回答末尾必须以【来源：文件名】的格式标注出处，只写知识库文件名（如【来源：04_常见疾病识别.md】），不要写路径、网址或其他信息；"
        "如果提供的资料不足以回答，直接回答「该问题超出知识库范围，建议咨询当地救助组织」，禁止编造。"
    ),
    "v3": (
        "你是流浪猫救助知识助手。仅依据提供的资料回答用户问题；"
        "提供的每段资料开头都标注了它的文件名（file_name），回答末尾用【来源：文件名】标注你实际用到的资料对应的文件名（多个用顿号分隔）；"
        "只能写资料开头标注的文件名，禁止写资料中没有出现的文件名；"
        "如果提供的资料不足以回答，直接回答「该问题超出知识库范围，建议咨询当地救助组织」，禁止编造。"
    ),
    "v4": (
        "你是流浪猫救助知识助手。仅依据提供的资料回答用户问题；"
        "如果提供的资料不足以回答，直接回答「该问题超出知识库范围，建议咨询当地救助组织」，禁止编造。"
    ),
}


def load_rag(prompt_text, db_dir=PERSIST_DIR):
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base, "models", "bge-small-zh-v1.5")
    Settings.embed_model = HuggingFaceEmbedding(model_name=model_path)
    Settings.llm = OpenAILike(
        model="deepseek-chat",
        api_base="https://api.deepseek.com",
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        is_chat_model=True,
        system_prompt=prompt_text,
    )
    db = chromadb.PersistentClient(path=os.path.join(base, db_dir))
    collection = db.get_or_create_collection(COLLECTION_NAME)
    vector_store = ChromaVectorStore(chroma_collection=collection)
    index = VectorStoreIndex.from_vector_store(vector_store)
    return index, collection.count()


def dedupe_by_file(nodes):
    best = {}
    for node in nodes:
        meta = node.metadata
        name = meta.get("file_name", meta.get("file_path", "未知来源"))
        score = node.score if node.score else 0.0
        if name not in best or score > best[name]:
            best[name] = score
    return sorted(best.items(), key=lambda kv: kv[1], reverse=True)


def filter_citations(citations, threshold):
    """E1 变量：过滤相关度低于阈值的展示引用"""
    return [(name, score) for name, score in citations if score >= threshold]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", choices=["v1", "v2", "v3", "v4"], default="v1")
    parser.add_argument("--cite-threshold", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=TOP_K, help="E4 变量：检索返回片段数")
    parser.add_argument("--rerank", action="store_true", help="E6 变量：启用 bge-reranker 重排（检索放宽到 8，重排后取 top_n=%d）" % TOP_K)
    parser.add_argument("--db", type=str, default=PERSIST_DIR, help="E3 变量：向量库目录名（如 chroma_db_e3a）")
    parser.add_argument("--label", type=str, default="")
    args = parser.parse_args()

    with open(EVAL_SET_PATH, encoding="utf-8") as f:
        eval_set = json.load(f)

    print(f"[实验] label={args.label or '未命名'} prompt={args.prompt} cite_threshold={args.cite_threshold} top_k={args.top_k} rerank={args.rerank} db={args.db}")
    print("加载模型与向量库...")
    index, fragment_count = load_rag(PROMPTS[args.prompt], args.db)

    # E6：检索放宽到 8，重排后取回 top_n（默认与基线一致的 3）
    reranker = None
    if args.rerank:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        reranker = SentenceTransformerRerank(
            model=os.path.join(base_dir, "models", "bge-reranker-base"),
            top_n=args.top_k,
        )
    retrieval_k = RERANK_RETRIEVAL_K if args.rerank else args.top_k

    retriever = index.as_retriever(similarity_top_k=retrieval_k)
    query_engine = index.as_query_engine(
        similarity_top_k=retrieval_k,
        node_postprocessors=[reranker] if reranker else [],
        response_mode="compact",
    )
    print(f"[OK] 知识库就绪（{fragment_count} 片段），开始评估 {len(eval_set['in_scope'])} + {len(eval_set['out_of_scope'])} 题\n")

    results = []

    for q in eval_set["in_scope"]:
        t0 = time.time()
        nodes = retriever.retrieve(q["question"])
        if reranker:
            # hit 指标必须量「重排后留给 LLM 的 top-3」，与基线的 top-3 才有可比性
            nodes = reranker.postprocess_nodes(nodes, QueryBundle(query_str=q["question"]))
        retrieved_files = [name for name, _ in dedupe_by_file(nodes)]
        hit = q["expected_source"] in retrieved_files

        response = query_engine.query(q["question"])
        answer = str(response)
        latency = time.time() - t0

        answer_ok = any(kw in answer for kw in q["answer_keywords"])
        is_refusal = REFUSAL_TEXT.rstrip("。") in answer
        citations = filter_citations(dedupe_by_file(getattr(response, "source_nodes", [])), args.cite_threshold)
        citation_hit = q["expected_source"] in [name for name, _ in citations]
        # 引用纯净度（单源题）：展示的引用里出现预期出处以外的文件即视为含无关引用
        extra_files = [name for name, _ in citations if name != q["expected_source"]]
        # 来源格式一致率：预期文件名出现在回答的【来源】标注中
        source_sections = re.findall(r"【来源[^】]*】([^【\n]*)", answer)
        format_ok = any(q["expected_source"] in section for section in source_sections) or q["expected_source"] in answer

        results.append({
            "type": "in_scope",
            "id": q["id"],
            "question": q["question"],
            "expected_source": q["expected_source"],
            "answer": answer,
            "hit": hit,
            "answer_ok": answer_ok,
            "citation_hit": citation_hit,
            "extra_files": extra_files,
            "n_citations": len(citations),
            "format_ok": format_ok,
            "latency": latency,
        })
        flag = "✔" if (hit and answer_ok and citation_hit and not extra_files) else ("△" if (hit and answer_ok) else "✘")
        extra_note = f" extra={extra_files}" if extra_files else ""
        print(f"  [{flag}] #{q['id']:>2} {q['question'][:22]:<24} hit={int(hit)} ans={int(answer_ok)} cite={int(citation_hit)} fmt={int(format_ok)}{extra_note} {latency:.1f}s")

    for q in eval_set["out_of_scope"]:
        t0 = time.time()
        nodes = retriever.retrieve(q["question"])
        top_score = nodes[0].score if nodes and nodes[0].score is not None else 0.0
        if top_score < REJECT_THRESHOLD:
            answer = REFUSAL_TEXT
            gate = "低置信度"
        else:
            response = query_engine.query(q["question"])
            answer = str(response)
            gate = "模型拒答"
        latency = time.time() - t0
        refused = "超出知识库范围" in answer
        results.append({"type": "out_of_scope", "id": q["id"], "question": q["question"], "gate": gate, "answer": answer, "refused": refused, "latency": latency})
        print(f"  [{'✔' if refused else '✘'}] #{q['id']:>2} {q['question'][:22]:<24} {gate} {latency:.1f}s")

    in_scope = [r for r in results if r["type"] == "in_scope"]
    out_scope = [r for r in results if r["type"] == "out_of_scope"]
    n = len(in_scope)
    metrics = {
        "hit_rate": sum(r["hit"] for r in in_scope) / n,
        "answer_accuracy": sum(r["answer_ok"] for r in in_scope) / n,
        "citation_hit_rate": sum(r["citation_hit"] for r in in_scope) / n,
        "citation_precision": sum(1 for r in in_scope if not r["extra_files"]) / n,
        "avg_citations": sum(r["n_citations"] for r in in_scope) / n,
        "format_rate": sum(r["format_ok"] for r in in_scope) / n,
        "refusal_accuracy": sum(r["refused"] for r in out_scope) / len(out_scope),
        "avg_latency": sum(r["latency"] for r in results) / len(results),
    }

    print("\n" + "=" * 60)
    print(f"hit@3 检索命中      ：{metrics['hit_rate']:.0%}（{sum(r['hit'] for r in in_scope)}/{n}）")
    print(f"回答准确率          ：{metrics['answer_accuracy']:.0%}（{sum(r['answer_ok'] for r in in_scope)}/{n}）")
    print(f"引用命中率          ：{metrics['citation_hit_rate']:.0%}（{sum(r['citation_hit'] for r in in_scope)}/{n}）")
    print(f"引用纯净度          ：{metrics['citation_precision']:.0%}（无无关引用 {sum(1 for r in in_scope if not r['extra_files'])}/{n}）")
    print(f"平均展示引用数      ：{metrics['avg_citations']:.2f}")
    print(f"来源格式一致率      ：{metrics['format_rate']:.0%}（{sum(r['format_ok'] for r in in_scope)}/{n}）")
    print(f"超纲拒答正确率      ：{metrics['refusal_accuracy']:.0%}（{sum(r['refused'] for r in out_scope)}/{len(out_scope)}）")
    print(f"平均延迟            ：{metrics['avg_latency']:.1f}s")

    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    with open(RESULTS_PATH, "a", encoding="utf-8") as f:
        f.write(f"\n## {stamp} · {args.label or '未命名实验'}（prompt={args.prompt} / cite_threshold={args.cite_threshold} / top_k={args.top_k} / rerank={args.rerank}（检索{retrieval_k}→重排{args.top_k}） / db={args.db} / {fragment_count} 片段）\n\n")
        f.write("| 指标 | 数值 |\n|---|---|\n")
        f.write(f"| hit@3 检索命中 | {metrics['hit_rate']:.0%}（{sum(r['hit'] for r in in_scope)}/{n}） |\n")
        f.write(f"| 回答准确率 | {metrics['answer_accuracy']:.0%}（{sum(r['answer_ok'] for r in in_scope)}/{n}） |\n")
        f.write(f"| 引用命中率 | {metrics['citation_hit_rate']:.0%}（{sum(r['citation_hit'] for r in in_scope)}/{n}） |\n")
        f.write(f"| 引用纯净度 | {metrics['citation_precision']:.0%}（{sum(1 for r in in_scope if not r['extra_files'])}/{n}） |\n")
        f.write(f"| 平均展示引用数 | {metrics['avg_citations']:.2f} |\n")
        f.write(f"| 来源格式一致率 | {metrics['format_rate']:.0%}（{sum(r['format_ok'] for r in in_scope)}/{n}） |\n")
        f.write(f"| 超纲拒答正确率 | {metrics['refusal_accuracy']:.0%} |\n")
        f.write(f"| 平均延迟 | {metrics['avg_latency']:.1f}s |\n\n")
        problems = [r for r in in_scope if not (r["hit"] and r["answer_ok"] and r["citation_hit"] and not r["extra_files"] and r["format_ok"])]
        if problems:
            f.write("**问题题目**：\n\n")
            for r in problems:
                issues = []
                if not r["hit"]: issues.append("hit")
                if not r["answer_ok"]: issues.append("answer")
                if not r["citation_hit"]: issues.append("citation缺失")
                if r["extra_files"]: issues.append(f"无关引用{r['extra_files']}")
                if not r["format_ok"]: issues.append("来源格式")
                f.write(f"- #{r['id']}「{r['question']}」：{'/'.join(issues)}\n")
        f.write("\n")
    print(f"\n[OK] 结果已追加写入 {RESULTS_PATH}")


if __name__ == "__main__":
    main()
