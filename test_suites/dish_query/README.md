# dish_query 菜品查询

测试 CUGA 菜品查询应用的基本功能。

## CUGA 配置

- **Model**: `test_02`
- **适用 CUGA 实例**: 后厨菜品管理场景

## 评测集

| Suite | 用例数 | 说明 |
|---|---|---|
| `basic` | 5 | 核心功能：列表、价格、分类、筛选 |
| `edge` | 4 | 边界情况：不存在菜品、模糊描述、空泛提问 |
| `regression` | 4 | 回归验证：早餐查询、多价格、错别字、饮品分类 |

## 运行

```bash
# 全部评测集
uv run python eval_cuga_remote.py --apps dish_query

# 只跑基础
uv run python eval_cuga_remote.py --apps dish_query --suite basic

# 只跑边界 + 回归
uv run python eval_cuga_remote.py --apps dish_query --suite edge,regression

# 单个 case
uv run python eval_cuga_remote.py --apps dish_query --task query_dish_list
```
