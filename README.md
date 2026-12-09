# 私有知识库框架（LangChain + LangGraph）

一个可直接运行的 RAG 服务：上传私有文档 → 切片 → 向量化存入 Chroma → LangGraph 编排「检索 / 相关性评判 / 查询改写 / 生成回答」→ Web 页面或 API 问答。

## 目录结构

```
app/
  config.py       环境变量配置
  embeddings.py   可插拔嵌入层（API / 本地哈希 / fastembed）
  vectorstore.py  Chroma 向量库封装
  ingest.py       txt/md/pdf/docx/csv/xlsx/html 解析与切片
  cleaning.py     范式化、结构保真、质量门禁、指纹与近重复判定
  graph.py        LangGraph 问答流程
  model_config.py 页面模型配置的持久化与覆盖逻辑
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

左侧是导航与历史会话，右侧是主内容区。通过导航可打开「问答」「资料库」「生成文档」和「模型设置」，地址栏参数 `?view=library`、`?view=draft` 和 `?view=model` 可直达对应页面。

**问答页**

- 每轮问答会自动存入历史会话（`data/sessions.db`），点击「＋ 新对话」只会清空当前页面，之前的对话仍保留在左侧列表里，随时可以点回去继续追问，引用来源也会一并恢复。
- 会话按「今天 / 昨天 / 最近 7 天 / 更早」分组，可按标题或内容搜索，鼠标移上去可以重命名（✎）或删除（✕）。
- 当前会话会写进地址栏（`?session=<id>`），刷新页面后自动回到同一个会话。
- 提问时可在输入框下方选择「检索范围」：全部文档或指定文件，页头会显示当前范围；点击回答下方的引用即可展开资料片段。切换检索范围会开启一个新对话（上下文不跨范围混用），旧对话同样保留在历史会话中。

**资料库页**

- 批量选择或拖入文档上传，按文件名搜索已入库文档；每行显示片段数、文件大小和上传时间。
- 「仅检索此文档」会跳回问答页并把检索范围限定到该文件；「删除」会移除文件及其索引。
- 最多保留 200 个会话、每个会话 200 条消息，超出后自动淘汰最久未更新的记录。

**生成文档页**

- 输入主题，选择全部资料或指定文件。可以先生成操作指南大纲再调整，也可以直接手动填写大纲。
- 确认大纲后逐章检索并实时显示正文。章节中断时保留已完成章节和当前片段，点击「继续生成草稿」可重试失败章节。点击已核验的引用可查看资料片段，缺少证据的章节会标为「待确认」。
- 支持在线编辑 Markdown 和下载带参考来源的 `.md` 文件。草稿保存在当前页面，刷新前请先下载。

**模型设置页**

- 在「模型列表」点「新增」，填写 OpenAI 兼容网关基地址、模型 ID 和该模型的 API Key。可填写显示名称，并在「高级参数」设置 Temperature 和请求超时。留空时分别使用模型默认温度和服务默认超时。
- 「测试连接」会发一次最小对话请求，可以在保存前验证表单。「保存配置」将模型加入列表，点击「启用此模型」后即时切换。编辑当前使用的模型时，「保存并应用」会即时更新运行配置。
- 每份配置独立保存 API Key。只有编辑同一份配置且网关和模型 ID 都保持原值时，才可留空沿用该配置的 Key。页面只显示是否已设置密钥。
- 从顶部可切回启动时读取的 `.env` 默认模型，已保存的配置仍可再次启用。旧版单模型页面配置会作为一条已保存的模型继续使用。
- 当前模型由同一服务的所有使用者共享，用于问答、查询改写和重排、文档生成。模型列表与密钥持久化于 `data/model_config.json`。嵌入模型仍由 `.env` 配置。

## 模型配置

### 页面配置

打开「模型设置」管理和切换模型。新配置可先保存，再按需启用。

### 环境变量配置

在 `.env` 中填写 OpenAI 兼容网关的基地址 `LLM_BASE_URL`、模型 ID `LLM_MODEL` 和密钥 `LLM_API_KEY`。客户端会在基地址后自动拼接 `/chat/completions`。

配置未完成时，服务仍支持上传文档，问答接口会提示补齐配置。填好后重启服务即可；如果当前启用了页面模型，可在模型设置页切换到 .env 默认模型。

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
| GET | `/api/health` | 模型、嵌入方案、分块数、会话数等状态，`llm_source` 标明配置来源（`page` / `env`） |
| GET | `/api/model-config` | 当前模型、环境默认模型及已保存列表，密钥仅返回设置状态 |
| PUT | `/api/model-config` | 创建或更新模型配置。传 `id` 更新已有配置，`activate: false` 仅保存，返回 `saved_id` |
| DELETE | `/api/model-config` | 切回环境默认模型，保留模型列表 |
| POST | `/api/model-config/{profile_id}/activate` | 启用已保存的模型 |
| DELETE | `/api/model-config/{profile_id}` | 删除尚未启用的模型配置 |
| POST | `/api/model-config/test` | 用表单中的配置测试连通性，不写入配置，返回 `{"ok": true/false, "message": "..."}` |
| POST | `/api/upload` | multipart 上传文档，返回 file_id 与分块数 |
| GET | `/api/documents` | 已入库文件列表，含 `chunks`、`size`、`uploaded_at` |
| DELETE | `/api/documents/{file_id}` | 删除文件及其向量 |
| GET | `/api/documents/{file_id}/quarantine` | 查看被质量门禁隔离的块 |
| GET | `/api/sessions` | 历史会话列表（按更新时间倒序） |
| POST | `/api/sessions` | 手动新建空会话，可带 `title` |
| GET | `/api/sessions/{session_id}` | 会话详情，含问答模式、全部消息与引用来源 |
| PATCH | `/api/sessions/{session_id}` | 重命名会话，`{"title":"..."}` |
| DELETE | `/api/sessions/{session_id}` | 删除会话及其消息 |
| POST | `/api/query` | 接收 `question` 和可选的 `history`、`use_knowledge_base`、`top_k`、`file_id`、`session_id`。会话信息通过响应的 `session` 字段返回。缺少同模式的指定会话时自动新建 |
| POST | `/api/drafts/outline` | 传入 `topic`，可选 `requirements` 和 `file_id`，返回 `sections` 章节标题列表 |
| POST | `/api/drafts/section` | 在大纲请求字段的基础上传入确认后的 `sections` 和从 0 开始的 `section_index`，返回本章 `markdown` 和 `sources` |
| POST | `/api/drafts/section/stream` | 请求与 `/api/drafts/section` 相同。逐行返回 JSON，`delta` 事件携带 `text`，`done` 事件携带最终 `markdown` 和 `sources`，流中断于服务端错误时返回 `error` 事件及 `detail` |

问答页默认开启「知识库问答」。关闭后可直接进行通用聊天。切换模式会开启新对话，历史会话会恢复各自的问答模式。

`use_knowledge_base` 默认为 `true`，使用 Chroma 向量检索和 BM25 关键词检索，可用 `file_id` 限定到指定文档。两路候选按倒数排名融合（RRF）合并去重，再由问答模型按相关性重排。`sources` 最多返回 `top_k` 条，每条来源的 `score` 为召回阶段的 RRF 分数。传入 `false` 时直接调用当前模型，跳过检索并返回空的 `sources`。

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

如果 HTTPS 模型网关需要通过宿主机回环地址上的 SOCKS 代理访问，在部署目录的 `.env` 中设置 `APP_NETWORK=host` 和 `HTTPS_PROXY=socks5h://127.0.0.1:18080`，端口按实际代理配置填写。两种 Bash 部署脚本都会读取网络模式。主机网络模式下应用直接监听宿主机的 8000 端口。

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

验证 Key 是否生效：`curl http://<IP>:8000/api/health` 中 `llm_ready` 应为 `true`。若 `llm_source` 为 `page`，说明模型由页面配置控制，改 `.env` 不会生效，可在「模型设置」页切回默认模型，或编辑当前页面模型。

## 入库清洗

上传链路为：解析 → 范式化 → 结构感知分块 → 质量门禁 → 指纹与近重复判定 → 写入 Chroma。

- **结构保真**：Markdown 表格整块切分且每段重复表头；代码块、列表项原子化；标题路径作为上下文前缀写入正文，并存入 `section_path` / `section` / `block_type` / `identifiers` 等元数据。
- **范式化**：NFKC、BOM/零宽字符、CRLF、空白与 HTML 实体归一；Markdown 链接同时保留锚文本与 URL；代码块内容不被改写。
- **质量门禁**：短块优先与相邻块合并（代码/表格块不受最短长度限制）；信息量过低的块写入 `data/quarantine/<file_id>.jsonl` 而非直接丢弃。可通过 `GET /api/documents/{file_id}/quarantine` 查看。
- **增量与去重**：按原始文件 SHA256 判定未变更上传并跳过重建；跨文档近重复用 SimHash 筛选候选 + Jaccard 确认，避免误删文档独有的限定条件。
- **脱敏**：`CLEAN_REDACT=true` 开启，可单独控制内网 IP 与凭据规则；默认关闭。
- **格式**：新增 `.xlsx`（标准库解析为 Markdown 表格）、`.html` / `.htm`；扫描版 PDF 需设置 `CLEAN_OCR_ENABLED=true` 并自行安装 `pytesseract`、`pdf2image` 以及 tesseract、poppler。

上传响应会返回 `quality`（保留/合并/去重/隔离数量与平均分）和 `index`（新增/移除/近重复跳过/是否未变更）。所有开关都在 `.env.example` 的 `CLEAN_*` 段落中，未配置时使用推荐默认值。

## 效果评测

`scripts/eval_questions.json` 是从两份测试问题集解析出的 125 道带期望文档的题目（appmarket 80、gallery 45）。`scripts/eval_retrieval.py` 只测检索、不调用大模型，可在容器内运行：

```bash
docker cp scripts/eval_questions.json private-rag:/tmp/eval_questions.json
docker cp scripts/eval_retrieval.py private-rag:/tmp/eval_retrieval.py
docker exec -e 'EVAL_EXCLUDE=06-测试问题集.md,gallery-99-知识库测试问题.md' \
  private-rag python3 /tmp/eval_retrieval.py /tmp/eval_questions.json
```

输出包含 `recall@1/3/5`、`mrr@5`、分组指标和未命中题目。`EVAL_EXCLUDE` 用于排除「测试问题集」自身——问题原文一旦入库，检索会优先命中题目所在文档，导致评测失真；生产环境也建议把这两份文件仅作评测集使用。

## 后续可扩展

- 在 `graph.py` 增加多轮对话压缩、重排序（reranker）
- 把 Chroma 换成 Milvus / Qdrant 以支撑更大规模数据
- 给上传和问答接口加鉴权（目前面向内网使用）
