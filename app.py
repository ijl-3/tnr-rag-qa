"""
Streamlit 网页问答界面：加载向量库与模型（缓存）→ 用户提问 → 检索 top3 → DeepSeek 生成带出处回答

运行方式（项目根目录，双击 run.bat 或虚拟环境激活后）：
    streamlit run app.py
浏览器自动打开 http://localhost:8501

说明：
- 检索最高相关度低于 REJECT_THRESHOLD 时直接拒答（不调用 LLM）
- 模型判断资料不足时同样拒答，且不显示引用（拒答与引用不并存）
"""

import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from dotenv import load_dotenv

load_dotenv()

import html
import re
import subprocess
import sys

import chromadb
import streamlit as st
from llama_index.core import Settings, VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai_like import OpenAILike
from llama_index.vector_stores.chroma import ChromaVectorStore

PERSIST_DIR = "chroma_db"
COLLECTION_NAME = "tnr_knowledge"
EMBED_MODEL_REPO = "BAAI/bge-small-zh-v1.5"

# 拒答阈值：检索最高相关度低于它时判定知识库未覆盖，直接拒答（不调用 LLM）
REJECT_THRESHOLD = 0.35
REFUSAL_TEXT = "该问题超出知识库范围，建议咨询当地救助组织。"
SYSTEM_PROMPT = (
    "你是流浪猫救助知识助手。仅依据提供的资料回答用户问题；"
    "如果提供的资料不足以回答，直接回答「该问题超出知识库范围，建议咨询当地救助组织」，禁止编造。"
)

EXAMPLE_QUESTIONS = [
    "TNR 的完整流程是什么？",
    "猫瘟潜伏期一般几天？",
    "两周龄幼猫多久喂一次奶？",
    "新猫到家不吃不喝怎么办？",
]

# 演示模式：示例问题的内置答案，内容摘自 data/ 知识库文档，均可在原文溯源。
# 目的：访客不填 Key 也能点击示例看到完整回答 + 真实检索引用，消除试用门槛。
# 走内置答案时仍会执行本地检索以生成真实引用与相关度，只是不调用 DeepSeek。
DEMO_ANSWERS = {
    "TNR 的完整流程是什么？": (
        "TNR 是 **Trap（抓捕）— Neuter（绝育）— Release（放归）** 的缩写，"
        "以绝育代替安乐死，从源头减少新生流浪动物。完整流程分四步：\n\n"
        "1. **前期准备**：选好能做母猫微创绝育的医院、筹备资金、安排术后休养场所；\n"
        "2. **T 抓捕**：食诱 + 抄网或诱捕笼，优先满 4 个月、体重 4 斤以上的未绝育猫；"
        "抓到后立即罩笼、盖毛毯减少应激；\n"
        "3. **N 绝育**：术前禁食禁水 6～8 小时，呼吸麻醉更安全；公猫一般住院三晚，"
        "母猫术后静养 5～7 天；剪耳标（公左母右）作为已绝育标记；\n"
        "4. **R 放归**：原地放归，母猫放归气温需在 10 ℃ 以上；亲人猫可转找领养。\n\n"
        "完整救助闭环是：名册登记 → 投喂 → TNR → 找领养 → 科普 → 宣传。"
    ),
    "猫瘟潜伏期一般几天？": (
        "猫瘟（猫泛白细胞减少症）的**潜伏期一般为 2～9 天**。\n\n"
        "典型症状：突然发高热、顽固性呕吐、腹泻、脱水、循环障碍、白细胞急剧减少。\n\n"
        "特别提醒：猫瘟病毒在环境中可残留 **6～12 个月**，对未免疫或抵抗力弱的猫是持续威胁，"
        "因此环境消毒非常关键，可用戊二醛类消毒剂（如 1:500 稀释）杀灭。"
    ),
    "两周龄幼猫多久喂一次奶？": (
        "约两周龄的新生奶猫需要**每 2 小时喂一次奶**，吃得少的半小时后还要补喂一次；"
        "晚上要定七八个闹钟起夜，睡不了整觉。约 20 天大时可放宽到每 4～6 小时一次。\n\n"
        "其他关键要点：\n"
        "- **奶温**约 38 ℃，滴在手背上温热不烫；\n"
        "- **必须让小猫趴着吃**，绝对不要像抱人类婴儿那样仰面喂——奶液极易呛入气管，"
        "导致肺炎或窒息；\n"
        "- 每次喂完用温水棉球轻擦尿道口和肛门，帮助排便。"
    ),
    "新猫到家不吃不喝怎么办？": (
        "新猫到家后**适应期约一周左右是正常的**：躲藏、偷偷少吃一点、不敢亲近人，"
        "之后会慢慢放松。\n\n"
        "处理要点：\n"
        "1. **提前布置躲避点**：柜子后、纸箱、床底、有遮挡的猫窝，让猫有安全感；\n"
        "2. **隔离必须彻底**：应激期若撞见原住民猫，应激会反复、适应期\"从头再来\"；\n"
        "3. **促食欲按温和到强力顺序**：先用猫条凑到嘴边诱惑（绝育后应激的猫前两天"
        "不吃不喝很常见，但通常抵抗不了猫条），也可试最爱的冻干；长时间完全拒食时，"
        "遵医嘱使用米氮平透皮剂；\n"
        "4. 有极端案例到家六天只吃半根猫条后逐渐恢复，不要过度焦虑；\n"
        "5. 若持续多日完全不吃不喝且精神萎靡，及时就医，警惕应激诱发脂肪肝。"
    ),
}

LOGO_SVG = (
    '<svg width="26" height="26" viewBox="0 0 26 26" fill="none" '
    'xmlns="http://www.w3.org/2000/svg">'
    '<circle cx="13" cy="13" r="12.2" stroke="#C2562B" stroke-width="1.1" opacity="0.55"/>'
    '<path d="M8.2 10.4c0-1.1.5-2.3 1.5-2.3 1 0 1.4 1.2 1.4 2.3" stroke="#C2562B" '
    'stroke-width="1.3" stroke-linecap="round"/>'
    '<path d="M15 10.4c0-1.1.4-2.3 1.4-2.3 1 0 1.5 1.2 1.5 2.3" stroke="#C2562B" '
    'stroke-width="1.3" stroke-linecap="round"/>'
    '<path d="M9.6 15.6c1.1 1.3 2.3 1.9 3.4 1.9s2.3-.6 3.4-1.9" stroke="#C2562B" '
    'stroke-width="1.3" stroke-linecap="round"/>'
    "</svg>"
)


def write_pooling_config(model_dir):
    """bge 仓库缺 1_Pooling/config.json 时 sentence-transformers 会报错，这里补一份（幂等）"""
    pooling_dir = os.path.join(model_dir, "1_Pooling")
    pooling_file = os.path.join(pooling_dir, "config.json")
    if os.path.isfile(pooling_file):
        return
    os.makedirs(pooling_dir, exist_ok=True)
    with open(pooling_file, "w", encoding="utf-8") as f:
        f.write(
            '{\n'
            '  "word_embedding_dimension": 512,\n'
            '  "pooling_mode_cls_token": true,\n'
            '  "pooling_mode_mean_tokens": false,\n'
            '  "pooling_mode_max_tokens": false,\n'
            '  "pooling_mode_mean_sqrt_len_tokens": false,\n'
            '  "pooling_mode_weightedmean_tokens": false,\n'
            '  "pooling_mode_lasttoken": false,\n'
            '  "include_prompt": true\n'
            '}\n'
        )


def download_embedding_model(model_dir):
    """下载 Embedding 模型：优先 ModelScope（国内快），失败回落到 hf-mirror"""
    last_err = None
    try:
        from modelscope import snapshot_download as ms_download

        ms_download(EMBED_MODEL_REPO, local_dir=model_dir)
        return "ModelScope"
    except Exception as exc:  # 没装 modelscope 或网络异常
        last_err = exc

    try:
        from huggingface_hub import snapshot_download as hf_download

        hf_download(EMBED_MODEL_REPO, local_dir=model_dir)
        return "hf-mirror"
    except Exception as exc:
        raise RuntimeError(
            f"Embedding 模型下载失败（ModelScope: {last_err}；hf-mirror: {exc}）"
        ) from exc


def ensure_assets(base):
    """云端首次启动自举：模型权重 + 向量库都不进 git，缺失时现场补齐"""
    model_dir = os.path.join(base, "models", "bge-small-zh-v1.5")
    has_weights = os.path.isdir(model_dir) and any(
        f.endswith((".safetensors", ".bin")) for f in os.listdir(model_dir)
    )
    if not has_weights:
        download_embedding_model(model_dir)
    write_pooling_config(model_dir)

    if not os.path.isdir(os.path.join(base, PERSIST_DIR)):
        subprocess.run(
            [sys.executable, os.path.join(base, "scripts", "ingest.py")],
            cwd=base,
            check=True,
        )
    return model_dir


@st.cache_resource(show_spinner="首次加载：正在初始化本地 Embedding 模型与向量库...")
def load_rag():
    """加载向量库（缓存，只在首次运行/页面刷新时执行一次）。LLM 按请求临时创建"""
    base = os.path.dirname(os.path.abspath(__file__))
    model_path = ensure_assets(base)

    Settings.embed_model = HuggingFaceEmbedding(model_name=model_path)

    db = chromadb.PersistentClient(path=os.path.join(base, PERSIST_DIR))
    collection = db.get_or_create_collection(COLLECTION_NAME)
    vector_store = ChromaVectorStore(chroma_collection=collection)
    index = VectorStoreIndex.from_vector_store(vector_store)
    return index, collection.count()


def dedupe_citations(source_nodes):
    """引用按文件去重，保留每个文件的最高相关度"""
    best = {}
    for node in source_nodes:
        meta = node.metadata
        name = meta.get("file_name", meta.get("file_path", "未知来源"))
        score = node.score if node.score else 0.0
        if name not in best or score > best[name]:
            best[name] = score
    return sorted(best.items(), key=lambda kv: kv[1], reverse=True)


def answer_question(index, question, api_key, demo_answer=None):
    """检索 + 生成，返回 (answer, citations, note)

    处理分支：
    1. 命中内置演示答案（示例问题且未填 Key）→ 用预置答案 + 真实检索引用，不调用 LLM
    2. 检索最高相关度低于阈值 → 直接拒答（不调用 LLM）
    3. 没有 API Key → 只做检索，返回片段预览（公开 demo 的降级模式）
    4. 正常 → 调用 DeepSeek 生成，模型拒答时不显示引用
    """
    answer, citations, note = "", [], ""
    try:
        # 第一道保险：先检索，最高相关度低于阈值直接拒答，不浪费 LLM 调用
        retriever = index.as_retriever(similarity_top_k=3)
        nodes = retriever.retrieve(question)
        top_score = nodes[0].score if nodes and nodes[0].score is not None else 0.0

        if demo_answer:
            # 演示模式：答案来自知识库原文（内置），引用用本次真实检索结果，不调用 LLM
            answer = demo_answer
            citations = dedupe_citations(nodes)
            note = "演示模式：内置答案（摘自知识库），引用为实时检索结果"
        elif top_score < REJECT_THRESHOLD:
            answer = REFUSAL_TEXT
            note = f"低置信度拒答：最高相关度 {top_score:.2f}，低于阈值 {REJECT_THRESHOLD}"
        elif not api_key:
            # 降级模式：去掉 Markdown 标题符号、压平空白，避免片段带 ## 渲染成大字
            raw = nodes[0].get_content()
            snippet = re.sub(r"^#{1,6}\s*", "", raw, flags=re.MULTILINE)
            snippet = re.sub(r"\s+", " ", snippet).strip()[:200]
            answer = (
                "**未填写 API Key**，暂时只展示检索结果。\n\n"
                f"知识库中最相关的内容：\n\n> {snippet}…\n\n"
                "在左侧填入你自己的 DeepSeek API Key 后，即可得到整合后的完整回答。"
            )
            citations = dedupe_citations(nodes)
            note = "降级模式：仅检索未生成"
        else:
            llm = OpenAILike(
                model="deepseek-chat",
                api_base="https://api.deepseek.com",
                api_key=api_key,
                is_chat_model=True,
                system_prompt=SYSTEM_PROMPT,
            )
            query_engine = index.as_query_engine(
                similarity_top_k=3, response_mode="compact", llm=llm
            )
            response = query_engine.query(question)
            answer = str(response)
            if REFUSAL_TEXT.rstrip("。") in answer:
                # 第二道保险：模型拒答时不显示引用
                note = "模型判断资料不足，已省略引用"
            else:
                citations = dedupe_citations(getattr(response, "source_nodes", []))
    except Exception as exc:
        answer = f"⚠️ 调用失败：{exc}\n\n请检查 API Key 是否有效、账户余额是否充足。"
    return answer, citations, note


def render_citations(citations, note):
    """引用与提示统一用小字条展示，样式由 CSS 控制"""
    for name, score in citations:
        st.caption(f"引用 · {name} · 相关度 {score:.2f}")
    if note:
        st.caption(f"ℹ️ {note}")


# ---------------- 页面配置与样式 ----------------

st.set_page_config(
    page_title="TNR 救助知识问答",
    page_icon="🐱",
    layout="centered",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
.stApp { background: #FAF7F2; }
[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; }

.block-container { max-width: 780px; padding-top: 2.6rem; padding-bottom: 7rem; }

.stApp, .stApp p, .stApp li, .stApp textarea {
    font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB",
                 "Microsoft YaHei", "Helvetica Neue", sans-serif;
}

.hero-kicker { font-size: .72rem; letter-spacing: .2em; color: #B65A32; margin-bottom: .55rem; }
.hero-title {
    font-family: Georgia, "Songti SC", "Noto Serif SC", "Source Han Serif SC", serif;
    font-size: 2rem; font-weight: 500; line-height: 1.3; letter-spacing: .01em;
    color: #2C2C2A; margin: 0 0 .7rem 0;
}
.hero-sub { font-size: .93rem; line-height: 1.85; color: #7A756C; margin: 0; max-width: 42em; }
.hero-rule { height: 1px; background: #EBE3D7; border: 0; margin: 1.6rem 0 1.3rem; }
.section-label { font-size: .74rem; letter-spacing: .14em; color: #A79F92; margin: .2rem 0 .7rem 0; }

.user-row { display: flex; justify-content: flex-end; margin: .1rem 0 1rem 0; }
.user-bubble {
    background: #F5E0D3; color: #4A2A18; border-radius: 14px 14px 3px 14px;
    padding: .7rem 1rem; max-width: 78%; font-size: .95rem; line-height: 1.75;
}

[data-testid="stChatMessage"] {
    background: #FFFFFF; border: 1px solid #EEE6DA; border-radius: 14px 14px 14px 3px;
    padding: 1rem 1.15rem; margin-bottom: 1rem; box-shadow: none;
}
[data-testid="stChatMessage"] p { font-size: .95rem; line-height: 1.85; color: #2C2C2A; }
[data-testid="stChatMessage"] [data-testid="stCaptionContainer"],
[data-testid="stChatMessage"] small {
    display: inline-block; background: #FBF4EC; border-left: 2px solid #D89A72;
    border-radius: 4px; padding: .3rem .65rem; margin: .18rem .35rem .18rem 0;
    color: #8A6A52; font-size: .78rem !important; line-height: 1.5;
}

[data-testid="stSidebar"] { background: #F4EFE7; border-right: 1px solid #EBE3D7; }
[data-testid="stSidebar"] * { color: #4A463F; }
[data-testid="stSidebar"] h2 {
    font-family: Georgia, "Songti SC", "Noto Serif SC", serif;
    font-size: 1.05rem; font-weight: 500; color: #3A362F; letter-spacing: .02em;
}
[data-testid="stSidebar"] [data-testid="stAlert"],
[data-testid="stSidebar"] [data-testid="stAlertContainer"],
[data-testid="stSidebar"] [data-testid="stAlertBody"] {
    background: #FBF4EC !important;
    border: 1px solid #EED9C8 !important;
    border-radius: 10px;
}
[data-testid="stSidebar"] [data-testid="stAlert"] *,
[data-testid="stSidebar"] [data-testid="stAlertContainer"] *,
[data-testid="stSidebar"] [data-testid="stAlertBody"] * { color: #8A5A38 !important; }
[data-testid="stSidebar"] [data-testid="stAlert"] div[data-testid="stMarkdownContainer"] p {
    font-size: .88rem;
}

.stButton > button {
    background: #FFFFFF; border: 1px solid #E7DCCC; color: #4A3B2F;
    border-radius: 999px; font-size: .85rem; padding: .42rem .9rem;
    transition: border-color .15s ease, color .15s ease, background .15s ease;
}
.stButton > button:hover { border-color: #C2562B; color: #B6552D; background: #FDF8F3; }

[data-testid="stChatInput"] { background: #FFFFFF; border: 1px solid #E7DCCC; border-radius: 14px; }
[data-testid="stChatInput"] textarea { color: #2C2C2A; font-size: .95rem; }
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)

# ---------------- 顶部标题区 ----------------

st.markdown(
    f"""
    <div class="hero-kicker">TNR · 流浪猫救助知识库</div>
    <div class="hero-title">救助知识问答</div>
    <p class="hero-sub">
        基于本地救助手册的检索增强生成（RAG）问答系统。回答只依据知识库内容，
        每条都标注出处；知识库未覆盖的问题会明确拒答，不做猜测。
    </p>
    <hr class="hero-rule" />
    """,
    unsafe_allow_html=True,
)

# ---------------- 侧栏：系统状态与使用提示 ----------------

with st.sidebar:
    st.markdown(f'<div style="margin-bottom:.6rem;">{LOGO_SVG}</div>', unsafe_allow_html=True)
    st.header("系统状态")
    index, fragment_count = load_rag()
    st.success(f"知识库就绪：{fragment_count} 个知识片段")
    st.caption(f"拒答阈值：相关度 < {REJECT_THRESHOLD} 时直接拒答")
    st.caption("检索 top-3 · 本地 Embedding · DeepSeek 生成")

    st.divider()
    st.subheader("API Key")
    env_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if env_key:
        api_key = env_key
        st.caption("已使用服务器预置 Key（本地部署模式）")
    else:
        api_key = st.text_input(
            "API Key（选填）",
            type="password",
            placeholder="sk-...（可留空）",
            help="仅用于本次会话调用 DeepSeek，不写入磁盘、不记录日志。"
                 "留空时点示例问题即可看完整回答，其他问题展示检索片段。",
        ).strip()
        if api_key:
            st.caption("已填入 Key，可以正常提问")
        else:
            st.info(
                "**不填 Key 也能体验**：点下方的示例问题，直接看完整回答与出处。"
                "其他问题会展示检索到的知识片段与出处。\n\n"
                "想对自己问的问题获得 AI 整合回答，再填 Key 即可；"
                "新账号在 platform.deepseek.com 注册有免费额度。"
            )

    st.markdown(
        "**可以这样问**\n"
        "- TNR 的完整流程是什么？\n"
        "- 猫瘟潜伏期一般几天？\n"
        "- 两周龄幼猫多久喂一次奶？\n\n"
        "也可以问一个知识库里没有的问题，观察系统的拒答行为。"
    )

# ---------------- 会话状态 ----------------

if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------- 处理新提问 ----------------
# 先取输入（chat_input 固定显示在页面底部），再决定是否渲染示例区，
# 保证提问后示例按钮立即消失

question = st.chat_input("输入你的问题，例如：猫瘟潜伏期一般几天？")
if not question:
    question = st.session_state.pop("pending_question", None)

# ---------------- 空状态：示例问题 ----------------

if not st.session_state.messages and not question:
    st.markdown(
        '<div class="section-label">没想好问什么？点下面的示例，无需填 Key 即可看到完整回答</div>',
        unsafe_allow_html=True,
    )
    for row_start in range(0, len(EXAMPLE_QUESTIONS), 2):
        cols = st.columns(2)
        for col, q in zip(cols, EXAMPLE_QUESTIONS[row_start:row_start + 2]):
            if col.button(q, key=f"example_{q}"):
                st.session_state.pending_question = q
                st.rerun()

# ---------------- 会话历史 ----------------

for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(
            f'<div class="user-row"><div class="user-bubble">'
            f'{html.escape(msg["content"])}</div></div>',
            unsafe_allow_html=True,
        )
    else:
        with st.chat_message("assistant", avatar="🐱"):
            st.markdown(msg["content"])
            render_citations(msg.get("citations", []), msg.get("note", ""))

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    st.markdown(
        f'<div class="user-row"><div class="user-bubble">{html.escape(question)}</div></div>',
        unsafe_allow_html=True,
    )

    with st.chat_message("assistant", avatar="🐱"):
        # 未填 Key 时，示例问题走内置答案（来自知识库），让访客零门槛看到完整效果
        demo_answer = DEMO_ANSWERS.get(question) if not api_key and not env_key else None
        with st.spinner("检索知识库并生成回答..."):
            answer, citations, note = answer_question(index, question, api_key, demo_answer)
        st.markdown(answer)
        render_citations(citations, note)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "citations": citations, "note": note}
    )
