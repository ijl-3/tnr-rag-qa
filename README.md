---
title: 流浪猫 TNR 知识库问答
emoji: 🐱
colorFrom: brown
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
---

# 流浪猫 TNR 知识库问答

基于本地救助手册的检索增强生成（RAG）问答系统。回答只依据知识库内容，并标注出处；知识库未覆盖的问题会明确拒答，不做猜测。

## 功能

- 基于 Streamlit 的中文问答界面
- 使用 `BAAI/bge-small-zh-v1.5` 生成中文向量
- 使用 Chroma 保存本地向量库
- 使用 LlamaIndex 检索 top-3 相关知识片段
- 可选调用 DeepSeek 生成整合回答
- 不填 API Key 时，示例问题仍可展示完整答案与真实引用
- 首次启动自动下载 Embedding 模型并构建向量库

## 本地运行

```bash
git clone https://www.modelscope.cn/studios/ijlijl/tnr-rag-qa.git
cd tnr-rag-qa

pip install -r requirements.txt
streamlit run app.py
```

浏览器访问 `http://localhost:8501`。

如需对自己的问题获得 AI 整合回答，可在页面侧栏填写 DeepSeek API Key。Key 仅用于当前会话，不写入磁盘。

## Docker 运行

```bash
docker build -t tnr-rag-qa .
docker run --rm -p 7860:7860 tnr-rag-qa
```

浏览器访问 `http://localhost:7860`。

## Hugging Face Spaces 部署

1. 在 Hugging Face 创建 Space。
2. 选择 **Docker** SDK。
3. 将本仓库文件上传到 Space，或关联 GitHub 仓库导入。
4. 确认仓库根目录包含 `Dockerfile`、`requirements.txt`、`app.py`、`data/` 和 `scripts/`。
5. Space 构建完成后，使用其提供的公网地址访问。

首次冷启动需要下载模型并构建向量库，耗时较长。免费 Space 也可能在一段时间无访问后休眠，HR 首次打开时可能需要等待实例启动。

## 可选环境变量

| 变量 | 说明 |
|---|---|
| `DEEPSEEK_API_KEY` | 服务器预置 DeepSeek Key；设置后所有访客共用该 Key，公网部署慎用 |
| `PORT` | Streamlit 监听端口，Docker 中默认 `7860` |

## 目录结构

```text
.
├── app.py                 # Streamlit 主程序
├── requirements.txt       # Python 依赖
├── Dockerfile             # Hugging Face Spaces / Docker 部署
├── data/                  # TNR 知识库 Markdown 文档
├── scripts/
│   ├── ingest.py          # 向量库构建
│   ├── query.py           # 命令行问答
│   └── evaluate.py        # 检索与问答评估
└── .streamlit/            # Streamlit 主题配置
```

## 原始 ModelScope 创空间

- 创空间：https://www.modelscope.cn/studios/ijlijl/tnr-rag-qa
- 源码：https://www.modelscope.cn/studios/ijlijl/tnr-rag-qa.git
