https://cloud.fynote.com/share/d/jA0JAHWpQ

agent短期记忆

短期记忆（Short-term Memory），也称为线程范围记忆（Thread-scoped Memory），是指应用程序在单个线程或会话中记住先前交互的能力，其本质是维护当前会话的完整对话历史，以实现多轮对话的连贯性、个性化响应及上下文感知。

在LangChain生态中，短期记忆被作为Agent状态（State）的一部分进行管理。状态通过线程范围的检查点（checkpointer）持久化到内存/数据库中，确保对话线程可随时恢复与继续。线程（Thread）是组织短期记忆的核心概念。线程（Thread）是组织短期记忆的核心单元，代表一个独立会话上下文，每个线程通过唯一标识符（thread_id）隔离不同对话的记忆。


https://www.runoob.com/langchain/langchain-intro.html

https://docs.langchain.com/oss/python/releases/changelog
langChain中文网
https://www.langchain.com.cn/docs/integrations/providers/




conda activate langchain_v1.2 
python -m pip install langgraph-checkpoint-mysql==3.0.0 pymysql==1.1.2 cryptography==46.0.3
pip install langgraph-checkpoint-postgres==3.0.4
python -m pip install langgraph-checkpoint-mysql==3.0.0 pymysql==1.1.2 cryptography==46.0.3 
python -m pip install aiomysql==0.3.2 asyncmy==0.2.11

python -m pip install langgraph-checkpoint-mysql==3.0.0 pymysql==1.1.2 cryptography==46.0.3 
python -m pip install aiomysql==0.3.2 asyncmy==0.2.11


```python
    resp = agent.invoke({
        "messages":[{
            "role":"user",
            "content":"我是张三,你知道我的年龄和爱好是什么"
        }]
    },config)
```
| 问题 | 答案 |
|------|------|
| `role` 有哪些选项 | `system` / `user` / `assistant` / `tool` / `developer` / `function`（已废弃） |
| 作用是什么 | 决定模型**如何解读**这条消息：命令（system）、请求（user）、历史（assistant）、外部数据（tool） |
| 最常用 | `user`（提问）、`assistant`（多轮历史）、`system`（规则） |
| `tool` 的硬性要求 | **必须带 `tool_call_id`**，否则 400 |
| LangChain 别名 | `human`→user、`ai`→assistant，能识别但建议统一用标准名 |
| `system` 该放哪 | 用 `create_agent(system_prompt=...)`，不要塞进 messages（更安全、不易被覆盖） |
| 安全红线 | 别把用户输入塞进 `system`（提权 → 提示注入） |
| 你第二个参数 `config` | 是 `RunnableConfig`（`recursion_limit`/`callbacks`/`thread_id` 等），不是消息 |


https://cloud.fynote.com/share/d/jA0JAHWpQ#4-4-2---beforemodel%E4%B8%AD%E9%97%B4%E4%BB%B6%E6%93%8D%E4%BD%9C%E7%9F%AD%E6%9C%9F%E8%AE%B0%E5%BF%86_69
4.4.2. @before_model中间件操作短期记忆

``state和context区别``

| 维度 | **`state`（AgentState）** | **`context`（Context）** |
|------|--------------------------|-------------------------|
| 本质 | **可变**：每次对话都会变化 | **不可变**：一次 invoke 内不变 |
| 生命周期 | 跨多次 invoke（配 checkpointer） | **单次 invoke**（下次要重新传） |
| 存储 | 交给 checkpointer（InMemory / MySQL） | 只存在当前运行时内存 |
| 能否被 LLM 看到 | ❌ **不自动**（要 middleware 注入 prompt） | ❌ 不自动（同上） |
| 谁读谁写 | 工具/中间件**读写**（`Command(update=...)`） | 工具/中间件**只读**（`runtime.context.xxx`） |
| 典型用途 | 短期记忆：`product_name`、`tool_call_count`、`messages` | 环境/配置：租户ID、用户权限、语言、debug 开关 |
| 传给谁 | `{"messages": [...], "product_name": "华为"}` | `context=MyContext(tenant_id="t1")` |
| 类比 | 会话变量（session） | 请求头（request headers） |


# 5.4. 短期记忆和长期记忆区别总结

如下是短期记忆和长期记忆区别：

| 对比维度 | 短期记忆（Short-term Memory） | 长期记忆（Long-term Memory） |
| :--- | :--- | :--- |
| **作用域** | 线程/会话范围记忆（Thread-scoped）。与单个会话线程（thread_id）绑定。 | 跨线程/会话记忆。存储在自定义命名空间（namespace）中，可被多个线程共享。 |
| **核心目的** | 保证单次对话的连贯性和上下文感知。 | 实现跨对话的个性化、知识积累和持续学习。 |
| **主要存储内容** | 对话的原始历史（messages列表）以及当前会话的状态数据。 | 从交互中提炼的结构化知识（如用户事实、行为经验、优化规则）。 |
| **管理组件** | 检查点（Checkpointer），如 InMemorySaver、PyMySQLSaver。 | 存储（Store），如 InMemoryStore、PostgresStore。 |
| **生命周期** | 随线程的创建而开始，随线程的销毁（或超时清理）而结束。 | 独立于任何特定线程，除非被显式删除，否则永久或长期存在。 |
| **访问方式** | 自动管理。Agent的状态在每个步骤后自动持久化到检查点，并在下次恢复。 | 手动控制。必须在工具（Tool）或自定义逻辑中，通过代码显式地调用 `store.put()` 或 `store.get()`。 |
| **典型应用场景** | 维持聊天上下文，让Agent记得用户在当前对话中刚说过的话。 | 记住用户的身份、偏好、历史行为。 |



```sql

drop database langchain_db;
CREATE DATABASE IF NOT EXISTS `langchain_db`
    DEFAULT CHARACTER SET utf8mb4
    DEFAULT COLLATE utf8mb4_bin;
```