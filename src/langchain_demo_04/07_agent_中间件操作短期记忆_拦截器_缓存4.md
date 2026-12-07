# ✅ 跑通了 —— 但**缓存仍然没生效**，我告诉你为什么

## 一、这次的关键数字

| 触发 | messages | `tool_call_count` |
|:---:|:---:|:---:|
| #1 | 1 | 0 |
| #2 | 3 | 1 |
| #3 | 6 | 1 |
| #4 | 9 | **3** |

**实际工具调用 3 次**（北京 ×1 + 上海 ×1 + 北京 ×1），计数 3 —— ✅ 一致。

---

## 二、🔴 缓存为什么还是一个都没命中

看第 6 条 AI 的两次调用：

```
🔧 调用 : get_weather({"city": "上海"})
🔧 调用 : get_weather({"city": "北京"})     ← ⭐ 北京！第一轮刚查过！
```

**第 3、8 条返回**：

```
[3] Tool  content: 北京的天气情况是晴朗的，温度适宜，适合外出。
[8] Tool  content: 北京的天气情况是晴朗的，温度适宜，适合外出。
```

**两条一模一样，都**没有**那个 `（🟢 缓存命中，未新调工具）` 的标记。**

### 根因：`cache_weather` 里**从来没往 state 写东西**

你保留了 `wrap_tool_call` 的骨架，但**写 state 的那步是空的**：

```python
@wrap_tool_call
def cache_weather(request, handler):
    result = handler(request)
    if request.tool_call.get("name") != "get_weather":
        return result
    content = getattr(result, "content", "") or ""
    if "缓存命中" in content:
        return result
    # ← 这里什么都没做，直接结束了（隐式 return None 被我上一轮提醒过）
    return result                      # 你补上了 return，但还是没写 state
```

而且更根本的问题：

| 环节 | 你的代码 | 实际结果 |
|------|---------|---------|
| 工具读缓存 | `cache = state.get("weather_cache", {})` | ✅ 写了 |
| **谁写缓存** | **没有代码写** | ❌ `weather_cache` 永远是 `{}` |
| 结果 | 每次都走"真实查询"分支 | ❌ 缓存永远不命中 |

**注意 `analyze_state` 的骨架输出**：

```
① 顶层结构
   messages                 : list（9 项）
   tool_call_count          : int
   ← 没有 weather_cache！连这个键都不存在
```

---

## 三、⭐ 为什么 `wrap_tool_call` 根本写不了 state

这是 LangGraph 的设计约束，你需要记住：

| 中间件能做什么 | 例子 |
|---------------|------|
| `before_model` **返回值会 merge 进 state** | `return {"tool_call_count": 3}` ✅ |
| **`wrap_tool_call` 的返回值是 ToolMessage，不进 state** | `return result` → 只是消息 ✅ |
| 想在 `wrap_tool_call` 里改 state | 必须 `return Command(update={...})` ⚠️ |

所以**你现在这条路走不通**：

```
cache_weather (wrap_tool_call)
    ↓ 想写 state
    ↓ 但没有合法途径（返回值必须是 ToolMessage/Command）
    ↓
weather_cache 永远是空的
    ↓
get_weather 每次读到的都是 {}
    ↓
每次都"真实查询"
```

---

## 四、三个能跑通的方案（选一个，建议 A）

### ⭐ 方案 A：`before_model` 里从 messages 反推缓存（最简单，10 行）

既然 `before_model` 的返回值能写 state，就在那里扫 messages 重建缓存：

```python
@before_model
def manage_state(state: CustomState, runtime: Runtime) -> Dict[str, Any] | None:
    tools = [m for m in state["messages"] if isinstance(m, ToolMessage)]
  
    # 从 ToolMessage 里重建缓存（约定返回格式："XX的天气情况是YYY"）
    cache = dict(state.get("weather_cache") or {})
    for m in tools:
        c = m.content if isinstance(m.content, str) else ""
        if "的天气情况是" in c and "缓存命中" not in c:
            city, val = c.split("的天气情况是", 1)
            cache[city.strip()] = val.strip().rstrip("。")

    return {
        "tool_call_count": len(tools),
        "weather_cache": cache,               # ⭐ 这里真正写进去了
    }
```

**验证方法**：

```python
for q in ["北京天气", "上海天气", "北京天气再说一遍"]:
    agent.invoke({"messages": [{"role": "user", "content": q}]}, config)
```

预期：
- 第 3 次问北京 → ToolMessage 里出现 `（🟢 缓存命中）`
- `tool_call_count` 不再是 3，而是**少于等于 2**（因为缓存命中时工具虽然被调用但不产生新结果……不对，还是会调）

⚠️ **这个方案有个局限**：工具**还是被调用了**（LLM 无法知道缓存命中），所以 `tool_call_count` 还是会增加。只是**返回值**变了。

**想要"连工具都不调"** → 必须让 LLM 知道已有数据 → 见方案 C。

---

### 方案 B：工具返回 `Command` 更新 state（LangGraph 官方方式）

```python
from langgraph.types import Command
from langgraph.prebuilt import InjectedState, InjectedToolCallId


@tool
def get_weather(
    city: str,
    state: Annotated[dict, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command:
    """获取指定城市的天气情况。

    Args:
        city: 要查询天气的城市名称
    """
    city = (city or "").strip()
    cache = dict(state.get("weather_cache") or {})

    if city in cache:
        return Command(update={
            "messages": [ToolMessage(
                content=f"{city}的天气情况是{cache[city]}（🟢 缓存命中）",
                tool_call_id=tool_call_id,
            )],
        })

    result = "晴朗的，温度适宜，适合外出"
    cache[city] = result
    return Command(update={
        "messages": [ToolMessage(
            content=f"{city}的天气情况是{result}",
            tool_call_id=tool_call_id,
        )],
        "weather_cache": cache,           # ⭐ 真的写进 state 了
    })
```

**验证**：这次 `weather_cache` 会出现在 `get_state().values` 里，第 3 次问北京会命中。

⚠️ **现在 `cache_weather` 中间件必须删掉** —— 工具已经自己负责了。

---

### 方案 C：让 LLM **看到缓存状态**，决定不再调（真正的"零工具调用"）

前面两个方案里，LLM 依然会调工具（它不知道缓存有了）。想彻底跳过工具调用，必须把缓存**注入 system prompt**：

```python
from langchain.agents.middleware import wrap_model_call


@wrap_model_call
def inject_cache(request, handler):
    cache = (request.state or {}).get("weather_cache") or {}
    if not cache:
        return handler(request)

    cache_text = "\n".join(f"- {k}: {v}" for k, v in cache.items())
    extra = (
        f"\n\n[本次会话已查询过的天气]\n{cache_text}\n"
        f"如果用户问的城市已在上面，直接使用已有数据回答，**不要再调用 get_weather**。"
    )
    return handler(request.override(
        system_prompt=(request.system_prompt or "") + extra
    ))
```

配合方案 A 或 B 的缓存写入，就能做到：

```
第1次问北京 → 调工具、写缓存
第2次问北京 → LLM 看到"已有北京数据" → 直接回答，tool_call_count 不变！
```

---

## 五、三种方案对比

| 方案 | 工具是否还会被调 | 缓存命中的表现 | 复杂度 |
|------|:---:|------|:---:|
| **A** `before_model` 反推 | ✅ 还会调 | 返回内容变化（含"缓存命中"），但工具仍执行 | ⭐ 低 |
| **B** `Command` 写 state | ✅ 还会调 | 同上，但 state 真更规范 | ⭐⭐ 中 |
| **C** 方案 A/B + 注入 prompt | ❌ **不会调** | `tool_call_count` 不增长 | ⭐⭐⭐ 高 |

**日常开发该用哪个？**

| 需求 | 用 |
|------|-----|
| 省 API 调用（比如天气 API 按次收费） | **C**（避免重复调工具） |
| 只是练习状态流转 | A 或 B |
| 生产项目做缓存 | **B + C**：工具用 `Command` 写 state，中间件注入 prompt 让 LLM 复用 |

---

## 六、另外 3 个可以顺手清理的点

| # | 现状 | 建议 |
|:-:|------|------|
| 1 | `from aiohttp.web_middlewares import middleware` | ❌ 完全没用，删掉（IDE 自动补全误加） |
| 2 | `tool_call_count = state.get(..., 0)` 后立刻被覆盖 | ❌ 死代码，删掉 |
| 3 | `print("before_model_state", state)` 打整坨 3000+ 字符 | 改成 `print(f"n={len(state['messages'])} count={...}")` |
| 4 | `weather_cache` 从未出现在 `get_state().values` | 说明从未被写入 —— 这正好是验证"缓存是否生效"的最快证据 |

---

## 七、这次执行质量的额外亮点 ⭐

模型这次的 reasoning 和最终回答都值得记：

### ① 主动识别"明天"超出能力

```
💭 思考 : "...There's no forecast capability. Let me call for 上海 and 北京 —
        but note the tool only returns current weather presumably, not tomorrow's forecast."
```

**它在调工具之前就意识到"明天"做不到**，但还是调了（因为至少能给出当前数据）。

### ② 最终回答非常严谨

```
⚠️ 有一点要说明：我的天气查询只能获取**当前**天气，没法直接给出"明天"的预报。
所以上面北京的信息是现在的实况，不能代表明天。
如果你需要明天的准确预报，建议看一下天气 App 或气象台发布的信息。

另外，如果你想要更具体的温度、湿度、风力数据，我的工具目前也提供不了。
```

**三层信息披露**：

| 层 | 内容 |
|:---:|------|
| 事实 | 上海晴朗、北京晴朗（都查了） |
| 边界 | 只能查当前、不能查明天 |
| 替代 | 建议看天气 App / 气象台 |

这是**教科书级别的"诚实 AI"行为** —— 比前几轮"推测江边风大"更进一步。

---

## 八、成本对比（session_006 的两轮）

| 指标 | 上一轮（不同城市） | **本轮（含"明天"陷阱）** |
|------|:---:|:---:|
| 模型调用 | 4 | 4 |
| 工具调用 | 2 | **3** |
| 输入 | 1596 | 1773 |
| 输出 | 190 | 376 |
| 思考 | 28 | **72** |
| 合计 | 1786 | **2149** |

思考 token 涨到 72，主要花在"明天能不能查"这个判断上（61 token）—— **这是值得花的**，因为它避免了一个错误回答。

---

## 总结

| 项 | 结论 |
|---|------|
| 计数正确 | ✅ `0 → 1 → 1 → 3`，与实际 3 次工具调用一致 |
| 🔴 **缓存未生效** | `weather_cache` 从来没被写过 —— 从 `get_state().values` 里根本看不到这个 key 就能证明 |
| 根因 | `wrap_tool_call` **无法直接写 state**（返回值只能是 ToolMessage 或 Command），你的 `cache_weather` 里"写 state"的代码从来没存在过 |
| ⭐ 最简修法 | 在 `before_model` 里从 messages 反推缓存并 `return {"weather_cache": cache}` |
| 官方修法 | 工具返回 `Command(update={..., "weather_cache": cache})` + `InjectedToolCallId` |
| 想彻底不调工具 | 在 `wrap_model_call` 里把缓存注入 system prompt，告诉 LLM "已有数据，别再调" |
| 清理项 | ① 删无用 `aiohttp` import ② 删死代码 `state.get(...)` ③ `print(state)` 精简 |
| ⭐ 本轮亮点 | 模型**主动识别"明天"超出工具能力**，最终回答分三层：事实 / 边界 / 替代方案 —— 教科书级诚实行为 |

**一句话总结**：`tool_call_count` 依然准确（3 次都对），但**缓存一次都没命中**，而且关键证据是 `get_state().values` 里根本没有 `weather_cache` 这个 key —— 因为 `wrap_tool_call` 的设计是不允许直接改 state 的，你那个 `cache_weather` 里"写缓存"的代码从来没实现过（上一轮补的 `return` 只是止血，不是解决）；要实现缓存，最简单的路是**在 `before_model` 里从 messages 反推并 `return {"weather_cache": cache}`**，更规范是**工具返回 `Command(update=...)`**，而想做到"连工具都不重复调"，还得把缓存注进 system prompt 让模型自己跳过。