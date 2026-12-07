```http
https://cloud.fynote.com/share/d/jA0JAHWpQ
```
我打开了这个页面 —— 正文是前端动态渲染的（页面上只有标题），我从页面内嵌的数据里读到了 4.3 节完整原文。下面是解读。

---

# 一、文档 4.3 节说了什么（原文要点）

> 默认情况下，Agent 底层是通过 **`AgentState`** 对象管理短期记忆（如对话历史），具体是通过 **`messages` key** 来存储所有对话消息。**一些复杂的业务场景中，我们可以通过继承和扩展基础的 `AgentState` 类，添加业务特定的记忆字段，实现自定义记忆状态，做到更精细化的状态管理。**

三步实现：

| # | 步骤 | 代码 |
|:-:|------|------|
| 1 | 扩展 `AgentState` | `class CustomAgentState(AgentState): user_id: str; hobby: list; other_info: dict` |
| 2 | `state_schema` 注入 | `create_agent(..., state_schema=CustomAgentState, checkpointer=InMemorySaver())` |
| 3 | 首次 invoke 传值 | `agent.invoke({"messages": [...], "user_id": ..., "hobby": ..., "other_info": ...}, config=config)` |

三条注意点（原文）：

1. **类中参数一定要包含所有自定义状态**，否则传入的状态参数不会被当作状态管理（会被丢弃）
2. 自定义字段**与默认的 `messages` key 同级**
3. **必须配 `checkpointer`**，且只需**首次 invoke** 传自定义状态，后续对话自动携带

---

# 二、自定义记忆状态通常用来做什么

核心一句话：**默认 `AgentState` 只有 `messages` 一个"抽屉"，自定义状态就是给自己多加几个抽屉，用来装"不属于对话、但必须跨轮记住"的东西。**

| # | 场景 | 典型字段 | 解决什么问题 |
|:-:|------|---------|-------------|
| 1 | **用户画像** | `user_id` / `vip_level` / `preferences` / `language` / `hobby` | 不用每轮重复说"我是 VIP、我说中文、我不吃辣" |
| 2 | **多轮任务槽位填充** | `origin` / `destination` / `date` / `passengers` / `filled` | 订票/订酒店：跨 5 轮把参数凑齐，不用模型从历史里硬扒 |
| 3 | **会话配置** | `tone` / `output_format` / `max_length` / `debug` | 用户第 1 轮说"以后都用表格回答"，后面自动生效 |
| 4 | **权限 / 多租户** | `tenant_id` / `role` / `permission_scope` | 工具侧鉴权，防止查到别人数据（**不能只靠模型自觉**） |
| 5 | **任务进度与计数** | `step_count` / `retry_count` / `last_action` | 超过 N 次就换策略、防止死循环 |
| 6 | **历史摘要** | `summary` / `key_facts` | 长对话压缩，避免 messages 无限膨胀 |
| 7 | **中间产物缓存** | `retrieved_docs` / `sql_result` / `tool_cache` | 避免重复调同一个贵工具 |
| 8 | **可观测标记** | `trace_id` / `ab_group` / `channel` | 埋点、A/B 实验、链路追踪 |

---

# 三、"状态管理"到底管理什么？

## 3.1 管理的是「一次运行中在节点间流动的共享黑板」

```
        用户 invoke(payload)
                ↓
   ┌──────────────────────────────┐
   │  AgentState（TypedDict）      │  ← 这就是"状态"
   │  ├─ messages: [...]           │  ← 默认唯一通道（对话历史）
   │  ├─ user_id: "user_001"       │  ← 你扩展的
   │  ├─ hobby: ["旅游","滑雪"]     │
   │  └─ other_info: {"age": 28}   │
   └──────────────────────────────┘
                ↓
      model 节点 读它 → 产出增量 → 写回
                ↓
      tools 节点 读它 → 产出增量 → 写回
                ↓
      每个超级步结束 → checkpointer 打一个快照
                ↓
      存进 MySQL（你刚看的 4 张表）
                ↓
      下次同 thread_id → 从快照恢复 → "接着上次继续"
```

## 3.2 具体管三层东西

| 层 | 内容 | 谁负责 |
|----|------|:---:|
| **① 数据形状** | 状态里有哪些 key（`messages` + 自定义字段） | `state_schema` |
| **② 数据流转** | 节点读/写哪些 key，如何合并（`Annotated[..., add_messages]` 这类 reducer） | 图 + reducer |
| **③ 数据持久化** | 每步存快照、按 `thread_id` 续档 | `checkpointer` |

## 3.3 和你刚看的数据库表的关系（重要联系）

**你每加一个自定义字段，就等于多一个 channel**：

```
state = {"messages": [...], "hobby": [...], "user_id": "u001"}
             ↓                     ↓              ↓
        channel: messages   channel: hobby   channel: user_id
             ↓                     ↓              ↓
   checkpoint_blobs 里各占一行（还带 version）
```

所以你以后在 `checkpoint_blobs` 里看到 `channel = 'hobby'`、`channel = 'user_id'`，那就是自定义记忆状态被存下来了 —— **这正好解释了上一轮那 4 张表里 `channel` 列的意义**。

---

# 四、例子 1：文档版（补上几个关键细节）

```python
from langchain.agents import create_agent, AgentState
from langgraph.checkpoint.memory import InMemorySaver

from init_llm import deepseek_llm


# ① 扩展状态
class CustomAgentState(AgentState):
    user_id: str          # 用户唯一标识
    hobby: list           # 用户爱好
    other_info: dict      # 其他信息


# ② 注入 state_schema + checkpointer
agent = create_agent(
    model=deepseek_llm,
    tools=[],
    state_schema=CustomAgentState,
    checkpointer=InMemorySaver(),      # ⚠️ 没它就不跨轮
)

config = {"configurable": {"thread_id": "user_001"}}

# ③ 首次 invoke 传自定义状态
result = agent.invoke(
    {
        "messages": [{"role": "user", "content": "你好，我是张三"}],
        "user_id": "user_001",
        "hobby": ["旅游、滑雪、喝茶"],
        "other_info": {"age": 28, "gender": "男"},
    },
    config=config,
)
print("AI:", result["messages"][-1].content)
print("状态:", agent.get_state(config))      # 看 hobby 等是否存住

# ④ 第二次只传 messages —— 自定义状态自动带过来
result = agent.invoke(
    {"messages": [{"role": "user", "content": "使用十个字介绍你自己"}]},
    config=config,
)
print("状态:", agent.get_state(config))      # hobby 仍在该 state 里
```

---

# 五、⭐ 但这里有个文档没说的关键坑：**状态里有 ≠ 模型能看见**

这是实际开发最容易踩的地方：

```python
# 你把 hobby 放进了 state
result = agent.invoke({"messages": [...], "hobby": ["滑雪"]}, config)

# 但模型的输入是什么？
# → 只有 system_prompt + state["messages"]
# → hobby 不会自动出现在 prompt 里！
```

**验证方法**：

```python
# 问模型"我的爱好是什么"
result = agent.invoke({"messages": [{"role": "user", "content": "我的爱好是什么？"}]}, config)
print(result["messages"][-1].content)
# 如果模型回答"不知道" → 证明它确实看不到 hobby
```

## 让模型"看见"的三种做法

### 做法 A：中间件注入 system prompt（推荐）

```python
from langchain.agents.middleware import wrap_model_call


@wrap_model_call
def inject_profile(request, handler):
    """把自定义状态拼进 system prompt"""
    st = request.state or {}
    if not st.get("hobby"):
        return handler(request)

    extra = (
        f"\n\n[当前用户画像]\n"
        f"- user_id: {st.get('user_id')}\n"
        f"- 爱好: {st.get('hobby')}\n"
        f"- 其他: {st.get('other_info')}\n"
        f"回答时可适当结合这些信息，但不要主动复述全部。"
    )
    new_request = request.override(system_prompt=(request.system_prompt or "") + extra)
    return handler(new_request)


agent = create_agent(
    model=deepseek_llm,
    tools=[],
    state_schema=CustomAgentState,
    checkpointer=InMemorySaver(),
    middleware=[inject_profile],        # ⭐
)
```

### 做法 B：让工具读 state

```python
from langgraph.prebuilt import InjectedState
from typing import Annotated
from langchain_core.tools import tool


@tool
def get_recommendation(
    query: str,
    state: Annotated[dict, InjectedState],        # ⭐ 工具直接读状态
) -> str:
    """根据用户爱好推荐内容。

    Args:
        query: 用户的请求
    """
    hobby = state.get("hobby") or []
    return f"基于你的爱好 {hobby}，推荐……"
```

### 做法 C：把画像塞进 system_prompt（静态，仅适合参数不变的情况）

```python
agent = create_agent(
    ...,
    system_prompt=f"当前用户是 {USER_ID}，爱好 {HOBBY}。",   # 是构建时常量
)
```

| 做法 | 适合 | 缺点 |
|------|------|------|
| A. middleware 注入 | ⭐ 画像随会话变化 | 需确认 `ModelRequest.override` 在你版本可用 |
| B. 工具读 state | 需要精确取用 | 模型得先想到调工具 |
| C. 静态 system_prompt | 单用户常驻 | 换用户要重建 agent |

---

# 六、例子 2：更实用的场景 —— **多轮槽位填充（订票）**

这才是自定义状态最典型的用途：

```python
from typing import Optional
from langchain.agents import create_agent, AgentState
from langgraph.checkpoint.memory import InMemorySaver


class BookingState(AgentState):
    """订票任务的槽位"""
    origin: Optional[str]
    destination: Optional[str]
    date: Optional[str]
    passengers: Optional[int]


agent = create_agent(
    model=deepseek_llm,
    tools=[],
    state_schema=BookingState,
    checkpointer=InMemorySaver(),
    system_prompt=(
        "你是订票助手。请把用户提供的信息补充到槽位中。"
        "槽位：origin 出发地、destination 目的地、date 日期、passengers 人数。"
        "每次回答前，先说明当前已收集的槽位和还缺什么。"
    ),
)

config = {"configurable": {"thread_id": "booking_001"}}

# 第 1 轮：只说了出发地
agent.invoke({"messages": [{"role": "user", "content": "我想从北京出发"}],
              "origin": "北京"}, config=config)

# 第 2 轮：说目的地
agent.invoke({"messages": [{"role": "user", "content": "去上海"}],
              "destination": "上海"}, config=config)

# 第 3 轮：说日期和人数
agent.invoke({"messages": [{"role": "user", "content": "下周三，两个人"}],
              "date": "下周三", "passengers": 2}, config=config)

# 随时查看槽位收集进度
st = agent.get_state(config)
print(st.values.get("origin"), st.values.get("destination"),
      st.values.get("date"), st.values.get("passengers"))
# 北京 上海 下周三 2
```

**相比"从 messages 里让模型自己扒参数"的优势**：

| | 靠 messages | 靠自定义状态 |
|---|:---:|:---:|
| 参数可靠性 | 模型可能读漏、读错 | ✅ 代码里就是准的 |
| 跨轮记忆 | 历史长了会被截断 | ✅ 独立字段永不丢 |
| 可校验 | 难 | ✅ 直接 `if not state["date"]: 追问` |
| token 成本 | 要把历史全带上 | ✅ 只取需要的字段 |
| 可续档 | 靠模型猜 | ✅ 存库、可恢复 |

---

# 七、6 个必须知道的坑

| # | 坑 | 说明 |
|:-:|----|------|
| 1 | **字段没写进类 → 被静默丢弃** | `invoke` 传了但类里没定义，不会报错，也不会存（文档 note 1） |
| 2 | **没配 checkpointer → 不跨轮** | `InMemorySaver()` / `PyMySQLSaver`，缺了就是"每轮新会话" |
| 3 | **`thread_id` 不一致 → 读不到旧状态** | 排查记忆问题的第一件事 |
| 4 | ⭐ **状态里有 ≠ 模型能看见** | 必须 middleware / 工具 / system_prompt 注入（文档未明说） |
| 5 | **新增字段后旧 checkpoint 没有该 key** | 读的时候用 `.get("hobby")` 兜底，别 `state["hobby"]` |
| 6 | **自定义字段会被序列化进 checkpoint** | 别塞不可序列化对象（DB 连接、HTTP client、大文件）；也别塞超大 list（每步都快照，会膨胀） |

---

# 八、第 4 章 vs 第 5 章：短期 vs 长期记忆

你这页的标题是《第4~5章 - Agent 短期记忆和Agent长期记忆》，4.3 属于**第 4 章（短期记忆）**：

| | 短期记忆（Ch.4） | 长期记忆（Ch.5） |
|---|---|---|
| 载体 | `AgentState` + **checkpointer** | **store**（`InMemoryStore` / 向量库 / 数据库） |
| 作用域 | **单个 `thread_id`**（一个会话） | **跨 thread / 跨用户** |
| 自定义方式 | `state_schema=自定义AgentState` | `store.put(namespace, key, value)` |
| 存哪 | `checkpoints` / `checkpoint_blobs` 表 | 你自己的表或向量库 |
| 典型内容 | 对话历史、槽位、当前画像 | 用户长期偏好、知识库、历史工单 |
| 举例 | "这次会话里我选了靠窗座位" | "这个用户历来偏好靠窗" |

**一句话区分**：

> **短期记忆 = 「这次对话我要记住什么」；长期记忆 = 「这个人永远该记住什么」。**

自定义记忆状态解决的是前者。

---

# 总结

| 问题 | 答案 |
|------|------|
| 自定义记忆状态用来做什么 | 给 `AgentState` **多加几个抽屉**，装"不属于对话正文、但必须跨轮记住"的业务数据：用户画像、任务槽位、会话配置、权限、计数、摘要、中间产物 |
| "状态管理"管理什么 | ① **数据形状**（`state_schema` 决定有哪些 key）② **数据流转**（节点读/写 + reducer 合并）③ **数据持久化**（checkpointer 按 `thread_id` 打快照） |
| 和你刚看的 MySQL 表什么关系 | 每个自定义字段 = 一个 **channel** → 在 `checkpoint_blobs` 里各占一行并带 version |
| 关键前提 | 必须 `checkpointer` + 稳定 `thread_id`；只需首次 invoke 传自定义值，之后自动携带 |
| ⭐ **文档没说的坑** | **状态里有不代表模型看得见** —— 模型只读 `messages` + `system_prompt`，要把 `hobby` 之类注入 prompt（middleware / 工具 / 静态 prompt）才行 |
| 典型例子 | 订票槽位填充：3 轮分别说出发地/目的地/日期人数，状态里逐个补齐，随时 `get_state()` 查看缺什么 |
| 边界 | 这是**短期记忆**（单 thread）；跨会话/跨用户的长期记忆要用第 5 章的 `store` |

**一句话总结**：自定义记忆状态就是把 `AgentState` 从"只有 `messages` 一个抽屉"扩展成"多个抽屉"，用来存用户画像、任务槽位、会话配置、权限、计数这类**必须跨轮准确记住、又不该混在对话正文里**的业务数据；它管理的是"一次运行中节点间流动的共享数据 + 每步快照持久化"，所以在你的 MySQL 里表现为 `checkpoint_blobs` 多出 `channel='hobby'` 这样的行；但务必记住**状态里有 ≠ 模型能看见**，要让模型用上这些字段，得通过 middleware 注入 system prompt 或让工具读 state。

---

# LangChain / LangGraph 记忆机制笔记

在 LangChain 生态里，记忆（Memory）通常按**作用范围**分为两类：短期记忆和长期记忆。现在官方主推的 Agent 框架是 **LangGraph**，记忆机制也主要围绕它来讲。LangChain 早期那套 `ConversationBufferMemory` 等 `Memory` 类已逐步弃用，不建议作为新项目起点。

---

## 一、短期记忆（Short-term Memory）

**定义**：单个会话 / 线程（thread）内的上下文，本质是**对话历史 + 当前图状态**。会话结束或切换 thread 后就不需要保留。

### 实现方式

#### 1. 状态 + Checkpointer（LangGraph 推荐）

LangGraph 的图有一个 `State`，短期记忆就是把 state 按 `thread_id` 持久化：

```python
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, MessagesState

builder = StateGraph(MessagesState)
# ... 添加节点和边
graph = builder.compile(checkpointer=MemorySaver())

config = {"configurable": {"thread_id": "user-123"}}
graph.invoke({"messages": [("user", "你好")]}, config)
# 同一 thread_id 再次调用，自动带上历史
```

**常用 checkpointer**

| Checkpointer | 适用场景 |
| --- | --- |
| `MemorySaver` | 内存，开发调试用 |
| `SqliteSaver` | 本地 / 单机持久化 |
| `PostgresSaver` | 生产环境持久化 |

**能力**

- 支持按 thread 恢复
- 支持时间旅行（回放某个 checkpoint）

#### 2. 消息裁剪 / 摘要

上下文不能无限增长，常见策略：

- **滑动窗口**：只保留最近 N 条消息
- **Token 裁剪**：用 `trim_messages` 按 token 数截断
- **摘要压缩**：超过阈值时调用 LLM 把旧消息总结成一段

```python
from langchain_core.messages import trim_messages

trimmer = trim_messages(max_tokens=2000, strategy="last", token_counter=model)
```

#### 3. 旧版方式（了解即可）

`RunnableWithMessageHistory` + `ChatMessageHistory`，或已弃用的 `ConversationBufferMemory`、`ConversationSummaryMemory` 等。

---

## 二、长期记忆（Long-term Memory）

**定义**：**跨会话、跨线程**持久化的信息，比如用户偏好、历史事实、经验总结。需要显式读写，不会自动进入上下文。

### 分类（借鉴认知科学）

| 类型 | 含义 | 例子 |
| --- | --- | --- |
| 语义记忆 | 事实 / 知识 | "用户是后端工程师" |
| 情景记忆 | 过往经历 | "上次我们讨论过 Spring Boot" |
| 程序记忆 | 规则 / 提示 / 技能 | "回复用户时用中文、简洁" |

### 实现方式：LangGraph Store

Store 是跨 thread 的 key-value 存储，支持命名空间和向量检索：

```python
from langgraph.store.memory import InMemoryStore
from langgraph.store.postgres import PostgresStore

store = InMemoryStore()          # 生产用 PostgresStore

# 写入
store.put(("users", "user-123"), "profile", {"name": "张三", "lang": "zh"})

# 读取
item = store.get(("users", "user-123"), "profile")
```

在节点里通过 `store` 参数访问：

```python
def remember(state, config, store):
    store.put(("users",), config["configurable"]["user_id"], {"pref": "..."})
```

### 语义检索

Store 可配置 embedding，实现按相似度搜索记忆：

```python
store = InMemoryStore(index={"embed": embeddings, "dims": 1536})

store.search(("users", "user-123"), query="用户喜欢什么语言")
```

### 写入与检索策略

**写入时机**

- **Hot path**：对话中由 Agent 主动调用工具写记忆，实时但增加延迟
- **Background**：对话结束后异步提取、总结、写入，更省时

**检索时机**

- 每次调用前根据当前输入做相似度检索，把相关记忆注入 prompt
- 或用工具让 Agent 自己决定何时 `search_memory`

**去重与更新**

- 同一事实多次写入需合并 / 覆盖，避免记忆膨胀

> LangChain 还提供了 **LangMem SDK**，封装了记忆提取、更新、检索的常见模式，可作为上层工具。

---

## 三、两者对比

| 维度 | 短期记忆 | 长期记忆 |
| --- | --- | --- |
| 范围 | 单 thread / 会话 | 跨 thread、跨会话 |
| 存储 | Checkpointer（state） | Store（KV + 向量） |
| 生命周期 | 会话级，可丢弃 | 长期持久 |
| 是否自动进上下文 | 是（作为 state） | 否，需检索注入 |
| 典型内容 | 对话消息、中间结果 | 用户画像、事实、经验 |
| 容量管理 | 裁剪、摘要 | 去重、合并、检索 |

---

## 四、实践建议

1. **短期记忆用 checkpointer + 消息裁剪**，控制 token 成本；
2. **长期记忆只在必要时引入**，否则会增加复杂度和延迟；
3. 长期记忆优先存**稳定、可复用**的信息（偏好、事实），不要什么都存；
4. 生产环境用 `PostgresSaver` + `PostgresStore`，避免内存方案丢数据；
5. 记忆写入最好**异步 / 后台**做，避免拖慢主对话。 