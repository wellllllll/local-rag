# 私有知识库框架（LangChain + LangGraph）

一个可直接运行的 RAG 服务：上传私有文档 → 切片 → 向量化存入 Chroma → LangGraph 编排「检索 / 相关性评判 / 查询改写 / 生成回答」→ Web 页面或 API 问答。

## 目录结构

```
app/
  config.py       环境变量配置
  embeddings.py   可插拔嵌入层（API / 本地哈希 / fastembed）
  vectorstore.py  Chroma 向量库封装
  ingest.py       txt/md/pdf/docx/csv 解析与切片
  graph.py        LangGraph 问答流程
  sessions.py     历史会话持久化（SQLite）
  main.py         FastAPI 服务与接口
  static/         内置 Web 界面
data/             上传文件、向量库与会话库持久化目录
scripts/          部署脚本
```

## 快速启动

```bash
cp .env.example .env
# 编辑 .env，填入 LLM_BASE_URL、LLM_MODEL 和 LLM_API_KEY

# 本机
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000

# 或 Docker
docker compose up -d --build
```

打开 `http://服务器IP:8000`。

页面采用主流 Agent 的布局：左侧是导航与历史会话，右侧是主内容区，通过左上角导航在「问答」和「资料库」两个页面之间切换（地址栏 `?view=library` 可直达）。

**问答页**

- 每轮问答会自动存入历史会话（`data/sessions.db`），点击「＋ 新对话」只会清空当前页面，之前的对话仍保留在左侧列表里，随时可以点回去继续追问，引用来源也会一并恢复。
- 会话按「今天 / 昨天 / 最近 7 天 / 更早」分组，可按标题或内容搜索，鼠标移上去可以重命名（✎）或删除（✕）。
- 当前会话会写进地址栏（`?session=<id>`），刷新页面后自动回到同一个会话。
- 提问时可在输入框下方选择「检索范围」：全部文档或指定文件，页头会显示当前范围；点击回答下方的引用即可展开资料片段。切换检索范围会开启一个新对话（上下文不跨范围混用），旧对话同样保留在历史会话中。

**资料库页**

- 批量选择或拖入文档上传，按文件名搜索已入库文档；每行显示片段数、文件大小和上传时间。
- 「仅检索此文档」会跳回问答页并把检索范围限定到该文件；「删除」会移除文件及其索引。
- 最多保留 200 个会话、每个会话 200 条消息，超出后自动淘汰最久未更新的记录。

## 模型配置

在 `.env` 中填写 OpenAI 兼容网关的基地址 `LLM_BASE_URL`、模型 ID `LLM_MODEL` 和密钥 `LLM_API_KEY`。客户端会在基地址后自动拼接 `/chat/completions`。

配置未完成时，服务仍支持上传文档，问答接口会提示补齐配置。填好后重启服务即可。

### 嵌入模型

可以通过 `EMBEDDING_BASE_URL` 和 `EMBEDDING_API_KEY` 指定嵌入网关，留空时沿用问答网关配置。`EMBEDDING_PROVIDER=auto` 的处理逻辑：

1. 用 `EMBEDDING_MODEL`（默认 `text-embedding-v3`）探测嵌入接口；
2. 可用 → 使用语义向量；
3. 不可用 / 未填 Key → 自动回退到本地字符 n-gram 哈希向量，完全离线可用。

填入 Key 后可先用 `curl -H "Authorization: Bearer $LLM_API_KEY" "${LLM_BASE_URL%/}/models"` 查看实际嵌入模型 ID，再修改 `EMBEDDING_MODEL`。切换 provider 会使用新的 collection（`kb_api` / `kb_hashing` / `kb_local`），旧向量不会混用；如需切换后复用文档，重新上传一次即可。

也可设 `EMBEDDING_PROVIDER=hashing` 强制离线；`local` 为可选模式，需自行安装 `fastembed` 并确保服务器能下载 Hugging Face 权重（当前默认镜像未包含它）。

## API

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | 模型、嵌入方案、分块数、会话数等状态 |
| POST | `/api/upload` | multipart 上传文档，返回 file_id 与分块数 |
| GET | `/api/documents` | 已入库文件列表，含 `chunks`、`size`、`uploaded_at` |
| DELETE | `/api/documents/{file_id}` | 删除文件及其向量 |
| GET | `/api/sessions` | 历史会话列表（按更新时间倒序） |
| POST | `/api/sessions` | 手动新建空会话，可带 `title` |
| GET | `/api/sessions/{session_id}` | 会话详情，含全部消息与引用来源 |
| PATCH | `/api/sessions/{session_id}` | 重命名会话，`{"title":"..."}` |
| DELETE | `/api/sessions/{session_id}` | 删除会话及其消息 |
| POST | `/api/query` | `{"question":"...", "history":[], "top_k":4}`，可传入 `file_id` 将检索限定为指定文档；可传 `session_id` 把本轮问答写入指定会话，不传或会话已不存在时自动新建，并在响应 `session` 字段返回会话信息 |

查询并用 Chroma 向量检索和 BM25 关键词检索。两路候选按倒数排名融合（RRF）合并去重，再由问答模型按相关性重排。`sources` 按最终顺序返回，最多 `top_k` 条。每条来源的 `score` 为召回阶段的 RRF 分数。

示例：

```bash
curl -F "file=@制度手册.pdf" http://127.0.0.1:8000/api/upload
curl -s http://127.0.0.1:8000/api/query -H 'Content-Type: application/json' \
  -d '{"question":"差旅住宿标准是多少？"}'
```

## 部署到服务器

服务器环境是 Podman 4.4.1（提供 docker CLI），没有 docker compose，因此用 `scripts/deploy.sh` 直接构建并运行：

```bash
python scripts/deploy_remote.py --host <IP> --user root --password '<密码>' --remote-dir /opt/private-rag
```

脚本会上传代码（不会覆盖服务器上的 `.env`），构建镜像并启动名为 `private-rag` 的容器，数据挂载在 `/opt/private-rag/data`。

如果服务器无法访问公网镜像仓库（本机环境即是如此），先在服务器上用内网 yum 源做一次基础镜像，再离线构建：

```bash
bash scripts/prepare_base.sh          # 生成 cclinux-python:3.9
export BASE_IMAGE=cclinux-python:3.9 WHEELS_DIR=/wheels
bash scripts/deploy.sh                # wheels 目录随代码一起上传，无需联网装依赖
```

后续改代码重新执行即可；只改 Key 则：

```bash
ssh root@<IP> 'vi /opt/private-rag/.env'      # 填 LLM_API_KEY
ssh root@<IP> 'docker restart private-rag'    # .env 是挂载文件，重启后自动生效
```

验证 Key 是否生效：`curl http://<IP>:8000/api/health` 中 `llm_ready` 应为 `true`。

## 后续可扩展

- 在 `ingest.py` 增加 OCR / Excel / 网页解析
- 在 `graph.py` 增加多轮对话压缩、重排序（reranker）
- 把 Chroma 换成 Milvus / Qdrant 以支撑更大规模数据
- 给上传和问答接口加鉴权（目前面向内网使用）
