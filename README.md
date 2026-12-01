# RAG知识库 · knowledge_base

基于 **LangGraph** 的企业知识库检索增强生成（RAG）系统。支持 PDF/Markdown 文档导入、
多路混合检索（稠密 + 稀疏向量）、重排序、流式答案生成，并提供 Web 前端页面。

## 一、整体流程

### 1. 文档导入流程

```
上传文件（MinIO）
  → a_node_entry              入口校验、建任务
  → b_node_pdf_to_md          MinerU 解析 PDF → Markdown
  → c_node_md_img             Markdown 图片上传 MinIO 并改写链接
  → d_node_document_split     父/子切片
  → e_node_item_name_recognition  商品/实体名识别
  → f_node_bge_embedding      BGE-M3 生成稠密 + 稀疏向量
  → g_node_import_milvus      写入 Milvus（稠密 + 稀疏混合索引）
```

### 2. 检索问答流程

```
用户问题
  → a_node_item_name_confirm     结合历史识别商品名、重写问题
  → b_node_search_embedding      Milvus 混合向量检索
  → c_node_search_embedding_hyde HyDE 假设性文档检索
  → d_node_web_search_mcp        MCP 联网检索补充
  → e_node_rrf                   RRF 多路结果融合
  → f_node_rerank                BGE Reranker 重排
  → g_node_answer_output         LLM 生成答案 + 流式输出 + 写历史
```

## 二、目录结构

```
knowledge_base/
├── config/                 # 各组件配置（LLM / Embedding / Milvus / MinIO / MinerU / Mongo）
├── processor/
│   ├── import_processor/   # 导入流程：base、state、config、exceptions、main_graph、nodes/
│   └── query_processor/    # 查询流程：base、state、config、main_graph、nodes/、prompt/
├── tool/                   # 日志、模型下载脚本
├── utils/                  # SSE、任务状态、Milvus、MinIO、Mongo、LLM、Embedding、Reranker 工具
├── web/
│   ├── api/                # import_service.py（导入服务）、query_service.py（查询服务）
│   └── page/               # import.html（导入页）、chat.html（问答页）
├── test/                   # 测试脚本
├── .env.example            # 环境变量模板
└── pyproject.toml
```

## 三、快速开始

### 1. 安装依赖

需要 Python 3.11 ~ 3.13，以及 [uv](https://docs.astral.sh/uv/)。

```bash
cd knowledge_base
uv sync
```

### 2. 配置环境变量

```bash
cp .env.example .env
```

按实际环境修改 `.env` 中的：

| 变量 | 说明 |
| --- | --- |
| `OPENAI_API_KEY` / `OPENAI_API_BASE` | 大模型服务（DashScope 兼容 OpenAI 协议） |
| `LLM_DEFAULT_MODEL` / `VL_MODEL` / `ITEM_MODEL` | 各节点使用的模型名 |
| `BGE_M3_PATH` / `BGE_DEVICE` / `BGE_FP16` | BGE-M3 向量模型本地路径与设备 |
| `BGE_RERANKER_LARGE` / `BGE_RERANKER_DEVICE` | BGE Reranker 重排模型 |
| `MILVUS_URL` / `CHUNKS_COLLECTION` | Milvus 地址与集合名 |
| `MONGO_URL` / `MONGO_DB` | MongoDB 地址与库名 |
| `MINIO_ENDPOINT` / `MINIO_ACCESS_KEY` / `MINIO_SECRET_KEY` / `MINIO_BUCKET_NAME` | MinIO 对象存储 |
| `MINERU_API_TOKEN` / `MINERU_BASE_URL` | MinerU PDF 解析服务 |

### 3. 准备基础设施

| 组件 | 用途 | 默认地址 |
| --- | --- | --- |
| Milvus | 向量库（稠密 + 稀疏混合检索） | `http://localhost:19530` |
| MongoDB | 元数据与会话历史 | `mongodb://localhost:27017` |
| MinIO | 原始文件与图片对象存储 | `localhost:9000` |
| MinerU | PDF → Markdown 结构化解析 | 由 `MINERU_BASE_URL` 指定 |

首次运行会自动创建 Milvus 集合、MinIO 桶与 Mongo 索引。

### 4. 启动服务

导入服务（默认端口 8000）：

```bash
uv run python -m web.api.import_service
# 或
uv run uvicorn web.api.import_service:app --host 0.0.0.0 --port 8000 --reload
```

- 导入页面：http://127.0.0.1:8000/import.html
- 接口文档：http://127.0.0.1:8000/docs

查询服务（默认端口 8001）：

```bash
uv run python -m web.api.query_service
# 或
uv run uvicorn web.api.query_service:app --host 0.0.0.0 --port 8001 --reload
```

- 问答页面：http://127.0.0.1:8001/chat.html
- 接口文档：http://127.0.0.1:8001/docs

## 四、接口一览

### 导入服务

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/import.html` | 文件导入页面 |
| POST | `/upload` | 上传 PDF/MD，返回 `task_ids` |
| GET | `/status/{task_id}` | 查询任务状态（`status` / `done_list` / `running_list`） |
| GET | `/health` | 健康检查 |

### 查询服务

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/chat.html` | 问答页面 |
| POST | `/query` | 提交问题，`is_stream=true` 时后台执行并返回 `session_id` |
| GET | `/stream/{session_id}` | SSE 长连接，推送 `ready` / `progress` / `delta` / `final` / `error` 事件 |
| GET | `/history/{session_id}` | 查询会话历史 |
| DELETE | `/history/{session_id}` | 清空会话历史 |
| GET | `/health` | 健康检查 |

SSE 事件数据格式：

```json
{"done_list": ["节点A"], "running_list": ["节点B"]}
{"text": "增量字符"}
{"answer": "完整答案", "status": "completed", "image_urls": ["..."]}
{"error": "错误详情"}
```

## 五、说明

- `utils/task_utils.py` 使用进程内内存字典保存任务状态，多进程部署时需改为 Redis 等外部存储。
- `utils/sse_utils.py` 为每个会话维护一条 `asyncio.Queue`，仅适用于单进程部署。
- BGE-M3 首次加载需要下载模型，可通过 `tool/download_bgem3.py` 预下载。
