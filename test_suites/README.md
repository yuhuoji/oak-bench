# Test Suites

每个子目录对应一个 CUGA 应用，每个应用可包含多个评测集（suite）。

## 目录结构

```
test_suites/
├── {app_name}/
│   ├── basic.json        # 基础功能评测集
│   ├── edge.json         # 边界测试评测集
│   ├── regression.json   # 回归测试评测集
│   ├── app.json          # 应用级元数据（可选，也可写在任一 suite 文件中）
│   └── README.md         # 应用说明（可选）
```

## Suite JSON 格式

```json
{
  "app_name": "dish_query",
  "display_name": "菜品查询",
  "cuga_model": "test_02",
  "suite_name": "basic",
  "suite_display_name": "基础功能",
  "suite_description": "核心查询功能验证",
  "test_cases": [
    {
      "name": "unique_case_id",
      "description": "人类可读描述",
      "intent": "用户输入（发送给 CUGA 的 user message）",
      "difficulty": "easy | medium | hard",
      "expected_output": {
        "response": "期望的自然语言答案（用于 L2 相似度 + L3 LLM judge）",
        "keywords": ["关键词1", "关键词2|替代词"]
      }
    }
  ]
}
```

- `suite_name` — 评测集名称（不填则取文件名，如 `basic.json` → `basic`）
- `app_name`、`display_name`、`cuga_model` — 应用级字段，写在任一文件中即可
- 旧格式 `suite.json` 仍兼容，自动识别为 suite name `default`

### 关键词语法

- `"猪肉"` — 响应必须包含此字符串（大小写不敏感）
- `"1元|1 元|￥1"` — 三选一即可（OR 匹配）
- `"re:\\d+元"` — 正则表达式（前缀 `re:`）

## 运行

```bash
# 查看所有应用及其评测集
uv run python eval_cuga_remote.py --list-apps

# 运行某应用的所有评测集
uv run python eval_cuga_remote.py --apps dish_query

# 只运行指定评测集
uv run python eval_cuga_remote.py --apps dish_query --suite basic
uv run python eval_cuga_remote.py --apps dish_query --suite edge,regression

# 跳过 LLM judge（快速验证 L1+L2）
uv run python eval_cuga_remote.py --apps dish_query --suite basic --no-judge
```

## 添加新应用

1. 创建目录：`test_suites/{your_app}/`
2. 写一个或多个 `{suite_name}.json`，设置 `app_name` 与目录名一致
3. 运行 `uv run python eval_cuga_remote.py --list-apps` 确认被识别
4. 运行 `uv run python eval_cuga_remote.py --apps {your_app}` 开始测试

## 现有应用

| 应用 | 评测集 | 用例数 | 说明 |
|---|---|---|---|
| `dish_query` | basic(5), edge(4), regression(4) | 13 | 菜品查询 |
