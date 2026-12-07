from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import after_model, before_model
from langchain_core.messages import ToolMessage, SystemMessage, RemoveMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.runtime import Runtime

from langchain_demo.my_llm import deepseek_llm, deepseek_pro_llm


@tool
def get_weather(city: str) -> str:
    """
    获取指定城市的天气,返回天气信息
    Args:
        city(str):要查询天气的城市名称
    Returns:
        str:包含天气信息的字符串
    """

    return f"{city}的天气是晴天"


@before_model
def print_before_model_state(state: AgentState, runtime: Runtime) -> dict | None:
    print("当前print_before_model_state ：", state)
    messages = state["messages"]
    return {"messages": messages}


@after_model
def custom_summarizer(state, runtime) -> dict | None:
    messages = state["messages"]
    threshold, max_retain = 10, 4

    if len(messages) <= threshold:
        return None

    # 配对保护：窗口首条是 ToolMessage 就继续往前扩
    retain = max_retain
    while retain < len(messages) and isinstance(messages[-retain], ToolMessage):
        retain += 1

    early, recent = messages[:-retain], messages[-retain:]
    if not early:
        return None

    def _render(m):
        if getattr(m, "tool_calls", None):
            calls = ", ".join(f"{c['name']}({c['args']})" for c in m.tool_calls)
            return f"ai: [调用工具 {calls}]"
        return f"{m.type}: {m.content}"

    prompt = (
            "请将以下对话总结为不超过200字的中文摘要，保留人物、地点、组织名称、"
            "主要对话内容和关键细节，避免冗长。\n\n对话历史:\n"
            + "\n".join(_render(m) for m in early)
    )

    try:
        summary = deepseek_pro_llm.invoke(prompt).content
    except Exception as e:
        print(f"[摘要] 失败 {type(e).__name__}: {e}")
        return None

    # 方案 B：只删除被摘要掉的那部分，保留原始 system
    original_system = [m for m in messages if isinstance(m, SystemMessage)]
    summary_msg = HumanMessage(content=f"[历史对话摘要] {summary}")

    return {"messages": [
        RemoveMessage(id=REMOVE_ALL_MESSAGES),
        *original_system,  # ← 保住 agent 的系统指令
        summary_msg,  # ← 摘要改用 HumanMessage
        *recent,
    ]}


config = {"configurable": {"thread_id": "session_id_00001"}}

# 只保留摘要中间件 + 一个极简打印,别的都去掉
agent = create_agent(
    model=deepseek_llm,
    tools=[get_weather],
    middleware=[print_before_model_state, custom_summarizer],
    checkpointer=InMemorySaver(),
)

for q in ["北京天气?", "我叫张三", "你怎么看我?", "我爱好DNF剑魂", "你知道我叫什么吗?"]:
    r = agent.invoke({"messages": [{"role": "user", "content": q}]}, config=config)
    print(f"[{len(r['messages'])}条]", r["messages"][-1].content)
    print("  首条消息类型:", type(r["messages"][0]).__name__)
    print("  首条内容:", r["messages"][0].content[:80])
