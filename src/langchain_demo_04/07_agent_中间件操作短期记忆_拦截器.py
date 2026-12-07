from typing import Any, Dict

from langchain.agents import create_agent
from langchain.agents.middleware import before_model
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import Runtime

from langchain_demo.my_llm import deepseek_llm


@tool
def get_weather(city: str) -> str:
    """
    获取指定城市的天气情况
    Args:
        city:  要查询天气的城市名称

    Returns:
        str: 包含城市天气信息的字符串

    """

    return f"{city}的天气情况是晴朗的，温度适宜，适合外出。"


def CustomState(AgentState):
    """扩展状态,记录工具调用次数"""
    tool_call_count: int

@before_model
def manage_state(state: CustomState, runtime: Runtime) -> Dict[str, Any] | None:
    """
    中间件逻辑
        1.更新对话轮次计数
        2.存储用户信息
    """
    print("before_model_state", state)
    print("before_model_runtime", runtime)
    # 从状态中获取自定义字段 tool_call_count
    tool_call_count = state.get("tool_call_count", 0)

    tool_call_count = len([msg for msg in state["messages"] if isinstance(msg, ToolMessage)])
    # for msg in state["messages"]:
    #     if isinstance(msg, ToolMessage):
    #         tool_call_count += 1

    print("状态中工具的调用次数是:", tool_call_count)
    # 返回修改后的状态和消息
    return {
        "tool_call_count": tool_call_count
    }


config = {"configurable":{"thread_id":"session_001"}}

agent = create_agent(
    model=deepseek_llm,
    middleware=[manage_state],
    tools=[get_weather],
    checkpointer=InMemorySaver(),
    state_schema=CustomState,
)

resp = agent.invoke({"messages": [{
    "role":"user",
    "content":"北京天气怎么样",
}]},config)


# for msg in resp["messages"]:
#     print(msg.content)

print(resp["messages"][-1].content)
print("++"*30)

resp1 = agent.invoke({"messages": [{
    "role":"user",
    "content":"上海外滩天气怎么样?",
}]},config)

# for msg in resp1["messages"]:
#     print(msg.content)

print(resp1["messages"][-1].content)
print("++"*30)

# 打印agent状态
print(agent.get_state(config))

print("++"*30)
print(agent.get_graph().draw_mermaid())