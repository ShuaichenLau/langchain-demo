from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import after_model, before_model, SummarizationMiddleware
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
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
def print_after_model_state(state: AgentState, runtime: Runtime) -> dict | None:
    print("当前print_after_model_state ：", state)
    messages = state["messages"]
    return {"messages": messages}


config = {"configurable": {"thread_id": "session_id_00001"}}

# 只保留摘要中间件 + 一个极简打印,别的都去掉
agent = create_agent(
    model=deepseek_llm,
    tools=[get_weather],
    middleware=[
        SummarizationMiddleware(
            model=deepseek_pro_llm,
            trigger=("messages", 6),     # 调大一点，让它别每轮都触发
            keep=("messages", 4),        # 至少保留一个完整 ReAct 回合
        ),
    ],
    checkpointer=InMemorySaver(),
)

for q in ["北京天气?", "我叫张三", "你怎么看我?", "我爱好DNF剑魂", "你知道我叫什么吗?"]:
    r = agent.invoke({"messages": [{"role": "user", "content": q}]}, config=config)
    print(f"[{len(r['messages'])}条]", r["messages"][-1].content)
    print("  首条消息类型:", type(r["messages"][0]).__name__)
    print("  首条内容:", r["messages"][0].content[:80])



