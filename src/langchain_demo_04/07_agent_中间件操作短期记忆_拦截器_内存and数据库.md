# ❌ 不行 —— `checkpointer` 只能传**一个**，但你的真实需求有 3 种解法

## 一、先明确：参数签名只接受单个

```python
agent = create_agent(
    ...,
    checkpointer=InMemorySaver(),        # 只接受一个 BaseCheckpointSaver 实例
)
```

```python
checkpointer=[InMemorySaver(), PyMySQLSaver(...)]     # ❌ 不会工作
checkpointer=InMemorySaver() + PyMySQLSaver(...)      # ❌ 类型不匹配
```

**LangGraph 的 checkpointer 是"单一持久化后端"** —— 它需要一个实现 `get_tuple / put / list / delete` 的对象，传列表没有任何代码会遍历它。

---

## 二、"内存 + 数据库"这个需求其实要想清楚：你要的是哪一种？

不同意图，解法完全不同：

| 你的真实意图 | 该用什么 |
|-------------|---------|
| **A. 想两边都写**（内存加速 + DB 持久化） | ⭐ **只用一个 DB checkpointer**，靠 DB 自身缓存 |
| **B. 想在内存里跑测试，生产换 DB** | 环境变量/配置切换 |
| **C. 真想两级缓存**（先查内存，miss 再查 DB） | 自己实现一个 **包装器 Checkpointer** |
| **D. 想同时保留"短期 + 长期"** | checkpointer + **store**（两个参数，各司其职） |

---

## 三、方案 A（推荐）：只要 DB Checkpointer

**"内存 + 数据库"最常见的误解**：以为要两个一起用。实际情况是：

```
InMemorySaver        = 开发调试用（进程重启即丢）
PyMySQLSaver         = 生产用（持久化，天然带连接池）
```

**生产环境只需要 `PyMySQLSaver`**，内存加速由 MySQL 自身的**缓冲池 + 索引**完成，不需要额外加一层。

```python
from langgraph.checkpoint.mysql.pymysql import PyMySQLSaver

DB_URI = "mysql+pymysql://root:admin@127.0.0.1:33306/langchain_db?charset=utf8mb4"

with PyMySQLSaver.from_conn_string(DB_URI) as checkpointer:
    checkpointer.setup()
    agent = create_agent(..., checkpointer=checkpointer)
    agent.invoke({"messages": [...]}, config)
```

> 你上一轮问了 checkpoint 的 4 张表，说明数据库已经建好 —— **这就是生产的正确做法**。

---

## 四、方案 B：按环境切换（开发内存 / 生产 DB）

```python
import os

from langgraph.checkpoint.memory import InMemorySaver


def build_checkpointer():
    env = os.getenv("APP_ENV", "dev")
    if env == "prod":
        from langgraph.checkpoint.mysql.pymysql import PyMySQLSaver
        return PyMySQLSaver.from_conn_string(DB_URI)     # 生产用 DB
    return InMemorySaver()                              # 开发用内存


agent = create_agent(..., checkpointer=build_checkpointer())
```

```bash
# 开发
python app.py

# 生产
set APP_ENV=prod
python app.py
```

---

## 五、方案 C：真要"两级缓存"——自己写包装器

如果你确实想要 **内存优先 + DB 兜底**（比如内存里最近 100 个会话，DB 存全量），就得自己实现 `BaseCheckpointSaver` 的**装饰器模式**：

```python
from typing import Any, Iterator, Optional, Sequence
from langgraph.checkpoint.base import (
    BaseCheckpointSaver, CheckpointTuple, Checkpoint, CheckpointMetadata,
)
from langchain_core.runnables import RunnableConfig


class TieredCheckpointer(BaseCheckpointSaver):
    """内存 + DB 双层缓存：读优先内存，写两边都写。"""

    def __init__(self, hot: BaseCheckpointSaver, cold: BaseCheckpointSaver):
        super().__init__()
        self.hot = hot          # 比如 InMemorySaver（快，会丢）
        self.cold = cold        # 比如 PyMySQLSaver（慢，持久）

    # ---------- 写：两边都写 ----------
    def put(self, config, checkpoint, metadata, new_versions):
        result = self.hot.put(config, checkpoint, metadata, new_versions)
        self.cold.put(config, checkpoint, metadata, new_versions)
        return result

    def put_writes(self, config, writes, task_id, task_path=""):
        result = self.hot.put_writes(config, writes, task_id, task_path)
        self.cold.put_writes(config, writes, task_id, task_path)
        return result

    # ---------- 读：先内存，miss 则 DB（顺手回填内存） ----------
    def get_tuple(self, config) -> Optional[CheckpointTuple]:
        t = self.hot.get_tuple(config)
        if t is not None:
            return t
        t = self.cold.get_tuple(config)
        if t is not None:
            # 回填到内存（注意：只回填 checkpoint，writes 需要另外处理）
            self.hot.put(
                config, t.checkpoint, t.metadata,
                t.checkpoint.get("channel_versions", {}),
            )
        return t

    def list(self, config, *, filter=None, before=None, limit=None
             ) -> Iterator[CheckpointTuple]:
        # 列表查询走 DB（内存里不一定是全量）
        return self.cold.list(config, filter=filter, before=before, limit=limit)

    def delete_thread(self, thread_id: str) -> None:
        self.hot.delete_thread(thread_id)
        self.cold.delete_thread(thread_id)

    # 异步版本同理：aput / aget_tuple / alist
```

用法：

```python
from langgraph.checkpoint.mysql.pymysql import PyMySQLSaver

with PyMySQLSaver.from_conn_string(DB_URI) as cold:
    cold.setup()
    checkpointer = TieredCheckpointer(hot=InMemorySaver(), cold=cold)
    agent = create_agent(..., checkpointer=checkpointer)
```

### ⚠️ 这个方案的 4 个坑

| # | 坑 | 说明 |
|:-:|----|------|
| 1 | **一致性风险** | 内存写成功但 DB 写失败 → 两处不一致（需事务或补偿） |
| 2 | **`list` 走 DB** | 历史回放会变慢（这是必要的，内存不全量） |
| 3 | **writes 回填** | checkpoint 能读回来，但 `checkpoint_writes` 表的数据要额外处理，否则"时间旅行"可能不完整 |
| 4 | **异步版本要一起实现** | `ainvoke` / `astream` 会走 `aget_tuple` / `aput`，只实现同步版会报错（和你之前 `wrap_tool_call` 那个坑同性质） |

**结论：除非有明确的性能瓶颈，否则不要上这套** —— 大多数场景"只用 DB"就够了。

---

## 六、方案 D：别把「短期记忆」和「长期记忆」搞混

这是**两个不同的参数**，可以同时用：

```python
agent = create_agent(
    model=deepseek_llm,
    tools=[...],
    checkpointer=PyMySQLSaver.from_conn_string(DB_URI),   # 短期：按 thread_id 存对话
    store=InMemoryStore(),                                 # 长期：跨 thread 存用户画像
)
```

| 参数 | 存什么 | 作用域 | 你之前学的 |
|------|--------|--------|-----------|
| `checkpointer` | 图状态（messages、自定义字段） | **单个 thread_id** | 短期记忆 |
| `store` | 用户偏好、事实、经验 | **跨 thread / 跨用户** | 长期记忆 |

**这才是"内存 + 数据库"最自然的组合方式**：

```python
from langgraph.store.memory import InMemoryStore
from langgraph.store.postgres import PostgresStore

agent = create_agent(
    ...,
    checkpointer=PyMySQLSaver.from_conn_string(DB_URI),   # DB 存对话历史
    store=PostgresStore(...),                              # DB 存长期记忆
)
```

或者混合：

```python
checkpointer=InMemorySaver(),      # 短期记忆放内存（会丢，适合 demo）
store=PostgresStore(...),          # 长期记忆放数据库（持久）
```

---

## 七、什么时候用哪种组合（决策表）

| 场景 | checkpointer | store |
|------|-------------|-------|
| **本地练习 / 跑通流程** | `InMemorySaver()` | `InMemoryStore()` |
| **单机生产（小流量）** | `SqliteSaver` | `SqliteStore` / 文件 |
| **生产（多实例）** | ⭐ `PyMySQLSaver` / `PostgresSaver` | ⭐ `PostgresStore` |
| **内存加速 + DB 持久** | 自定义 `TieredCheckpointer`（方案 C） | — |
| **有 Redis 想用** | 需自己实现（无官方 saver） | `RedisStore`（社区） |
| **只想换环境不改代码** | 方案 B（环境变量切换） | 同 |

---

## 八、你要"内存 + 数据库"最简单的一条路

```python
import os
from langgraph.checkpoint.memory import InMemorySaver


def build_checkpointer():
    """开发用内存、生产用 MySQL —— 一行切换"""
    if os.getenv("APP_ENV") == "prod":
        from langgraph.checkpoint.mysql.pymysql import PyMySQLSaver
        saver = PyMySQLSaver.from_conn_string(DB_URI)
        saver.setup()
        return saver
    return InMemorySaver()


agent = create_agent(
    model=deepseek_llm,
    tools=[get_weather],
    middleware=[manage_state],
    checkpointer=build_checkpointer(),
    state_schema=CustomState,
)
```

**为什么这样就够了**：

| 你的期望 | 这个方案做了什么 |
|---------|----------------|
| 开发时快 | ✅ `InMemorySaver` 零 IO |
| 生产时持久 | ✅ `PyMySQLSaver` 落库 |
| 不写两套代码 | ✅ 只切环境变量 |
| 不需要"内存 + DB 同时" | ✅ 因为**同一个进程内**，DB saver 本身已足够快 |

---

## 总结

| 问题 | 答案 |
|------|------|
| 能传多个 checkpointer 吗 | ❌ **不能**，参数只接受单个 `BaseCheckpointSaver` |
| "内存 + 数据库"想做的是？ | 先分清 4 种意图：A 太天真 / B 换环境 / C 两级缓存 / D 短期+长期 |
| **推荐做法** | 生产**只用 `PyMySQLSaver`**，内存加速由 MySQL 缓冲池完成；开发用 `InMemorySaver`，靠环境变量切换 |
| 真要两级缓存 | 自己写 `TieredCheckpointer(hot=InMemorySaver, cold=PyMySQLSaver)`，注意一致性、writes 回填、异步版本 |
| 别搞混的两个参数 | `checkpointer`（短期，按 thread）和 `store`（长期，跨 thread）**可以同时用**，这才是"内存 + DB"最自然的组合 |
| 验证方案生效 | `get_state(config)` 能读到就是生效；换个进程重启还在 → 是 DB；重启就丢 → 是内存 |

**一句话总结**：`checkpointer` 只能传一个，不能写 `[InMemorySaver(), PyMySQLSaver()]`；"内存 + 数据库"的正确理解通常是**开发用 `InMemorySaver`、生产用 `PyMySQLSaver`，靠环境变量一行切换**，而不是真的两层并存 —— 真要两级缓存得自己实现 `BaseCheckpointSaver` 包装器（注意一致性、writes 回填和异步版本三个坑）；而如果你的目的是"短期对话 + 跨会话用户画像"，那就该用 `checkpointer` + `store` 两个参数分别配置。