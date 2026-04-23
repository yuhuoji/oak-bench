# CUGA 远程评测指南

## 环境准备

### 1. Python 环境

```bash
cd oak-bench
uv venv
source .venv/bin/activate
uv sync
```

### 2. 环境变量

复制 `.env.example` 或直接编辑 `.env`：

```bash
cp .env.example .env
```

`.env` 需要配置：

```env
# CUGA 端点（必需）
# 本地调试：CUGA_BASE_URL=http://localhost:7860/api/gateway/v1/endpoints
# 远程（默认）：
CUGA_BASE_URL=https://ea-ace-dev.staging.kuaishou.com/api/gateway/v1/endpoints
CUGA_API_KEY=你的CUGA API Key
CUGA_MODEL=test_02

# WanQing API（LLM Judge L3 层需要）
OPENAI_API_KEY=你的WanQing API Key
OPENAI_BASE_URL=https://wanqing-api.corp.kuaishou.com/api/gateway/v1

# LLM Judge 模型（默认 Sonnet 4.5）
LLM_JUDGE_MODEL=ep-d08nea-1774944850986715026
```

### 3. 确保 CUGA 实例可达

评测脚本通过 HTTP 调用 CUGA 的 OpenAI 兼容接口：

```bash
# 验证 CUGA 可达（使用 .env 中配置的端点）
curl -s $CUGA_BASE_URL/chat/completions \
  -H "Authorization: Bearer $CUGA_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"test_02","messages":[{"role":"user","content":"你好"}]}' | head -c 200
```

---

## 运行评测

### 方式一：交互式（推荐）

直接运行，不加任何参数：

```bash
uv run python eval_cuga_remote.py
```

会进入交互选择界面：
1. 选择要测试的应用（Space 切换，Enter 确认）
2. 选择评测集（basic/edge/regression）
3. 是否启用 LLM Judge
4. 难度过滤
5. 确认后自动运行

### 方式二：命令行参数

```bash
# 查看所有可用应用和评测集
uv run python eval_cuga_remote.py --list-apps

# 运行指定应用的全部评测集
uv run python eval_cuga_remote.py --apps dish_query

# 只运行指定评测集
uv run python eval_cuga_remote.py --apps dish_query --suite basic
uv run python eval_cuga_remote.py --apps dish_query --suite edge,regression

# 按难度过滤
uv run python eval_cuga_remote.py --apps dish_query --difficulty easy

# 运行单个 case
uv run python eval_cuga_remote.py --apps dish_query --task query_dish_list

# 跳过 LLM Judge（只跑 L1 关键词 + L2 相似度，速度快）
uv run python eval_cuga_remote.py --apps dish_query --no-judge

# 覆盖模型名
uv run python eval_cuga_remote.py --apps dish_query --model my_model
```

### CLI 参数一览

| 参数 | 说明 | 示例 |
|---|---|---|
| `--list-apps` | 列出所有应用和评测集 | |
| `--apps` | 指定应用（逗号分隔，或 `all`） | `--apps dish_query` |
| `--suite` | 指定评测集（逗号分隔） | `--suite basic,edge` |
| `--task` | 运行单个 case | `--task query_dish_list` |
| `--difficulty` | 按难度过滤 | `--difficulty easy` |
| `--no-judge` | 跳过 L3 LLM Judge | |
| `--model` | 覆盖 CUGA 模型名 | `--model test_02` |
| `--base-url` | 覆盖 CUGA 端点 | |
| `--api-key` | 覆盖 CUGA API Key | |

---

## 评测结果

每次运行会在 `results/{YYYYMMDD_HHMMSS}/` 下生成：

- `{app_name}.json` — 完整原始数据（每个 case 的详细评分）
- `summary.md` — Markdown 报告

### 三层评测说明

| 层级 | 方法 | 说明 |
|---|---|---|
| **L1** | 关键词匹配 | 检查响应是否包含预期关键词，支持 OR 语法和正则 |
| **L2** | 字符串相似度 | rapidfuzz token_set_ratio，衡量文本相似程度 |
| **L3** | LLM-as-Judge | 用大模型评判语义正确性（0.0-1.0），走 WanQing API |

**最终评分逻辑**：L2 或 L3 任一达到 0.9 阈值即判定为 pass。

> 注意：CUGA 返回的回复通常比预期答案详细（包含价格、配料等额外信息），
> 导致 L2 相似度偏低（0.05-0.35），这是正常的。L3 LLM Judge 能正确
> 识别语义正确的回复，是评测的关键层。

---

## 测试用例管理

### 目录结构

```
test_suites/
└── dish_query/              # 应用名 = 目录名
    ├── basic.json           # 基础功能（5 cases）
    ├── edge.json            # 边界测试（4 cases）
    └── regression.json      # 回归测试（4 cases）
```

### 添加新应用

1. 创建 `test_suites/{app_name}/` 目录
2. 创建一个或多个 `{suite_name}.json`：

```json
{
  "app_name": "your_app",
  "display_name": "你的应用",
  "cuga_model": "your_model_name",
  "suite_name": "basic",
  "test_cases": [
    {
      "name": "case_id",
      "description": "用例描述",
      "intent": "发送给 CUGA 的用户消息",
      "difficulty": "easy",
      "expected_output": {
        "response": "期望的回答（用于 L2 + L3）",
        "keywords": ["关键词1", "词A|词B", "re:\\d+元"]
      }
    }
  ]
}
```

3. 验证：`uv run python eval_cuga_remote.py --list-apps`

### 关键词语法

| 语法 | 说明 | 示例 |
|---|---|---|
| 普通字符串 | 响应必须包含（大小写不敏感） | `"猪肉"` |
| `\|` 分隔 | OR 匹配，任一即可 | `"1元\|1 元\|￥1"` |
| `re:` 前缀 | 正则表达式 | `"re:\\d+\\s*元"` |

---

## 常见问题

**Q: 运行很慢？**
每个 case 需要调用 CUGA（5-20s）+ LLM Judge（2-5s）。用 `--no-judge` 可跳过 L3 加快速度。

**Q: L2 相似度很低但 L3 很高？**
正常。CUGA 回复比预期答案详细，L2 按字面匹配会偏低。L3 理解语义，才是核心评判标准。

**Q: `asyncio.run() cannot be called from a running event loop`？**
已修复。交互模式使用 `ask_async()` 避免事件循环冲突。

**Q: 怎么只重跑失败的 case？**
目前需手动用 `--task case_name` 逐个重跑。`--retry-failed` 功能待开发。
