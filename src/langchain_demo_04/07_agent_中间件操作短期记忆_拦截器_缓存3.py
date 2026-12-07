from typing import Any, Dict, Annotated

from langchain.agents import create_agent, AgentState
from langchain.agents.middleware import before_model, wrap_tool_call
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import InjectedState
from langgraph.runtime import Runtime

from demo.out_resp import analyze_state
from langchain_demo.my_llm import deepseek_llm

_WEATHER_CACHE: dict[str, str] = {}          # 进程级缓存


# TODO 缓存需要学习研究 2026年12月4日17:09:12


@tool
def get_weather(city: str, state: Annotated[dict, InjectedState]) -> str:
    """
    获取指定城市的天气情况
    Args:
        city:  要查询天气的城市名称

    Returns:
        str: 包含城市天气信息的字符串

    """

    cache = state.get("weather_cache",{})
    if city in cache:
        return f"{city}的天气情况是{cache[city]} （🟢 缓存命中，未新调工具）"

    print(f"🔴 真实查询：{city}")
    result = "晴朗的，温度适宜，适合外出"
    _WEATHER_CACHE[city] = result
    return f"{city}的天气情况是晴朗的，温度适宜，适合外出。"


class CustomState(AgentState):
    """扩展状态,记录工具调用次数"""
    tool_call_count: int
    weather_cache: dict | None  # {"北京": "晴朗，25度"}

@wrap_tool_call
def cache_weather(request, handler):
    """工具执行后,需要把成功的天气结果写进state
    """
    result = handler(request)
    if request.tool_call.get("name")!="get_weather":
        return result

    content = getattr(result, "content", "") or  ""
    if "缓存命中" in content:
        return result

    return result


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

    print("状态中工具的调用次数是:", tool_call_count)
    # 返回修改后的状态和消息
    return {
        "tool_call_count": tool_call_count
    }


config = {"configurable": {"thread_id": "session_006"}}

agent = create_agent(
    model=deepseek_llm,
    middleware=[manage_state,cache_weather],
    tools=[get_weather],
    checkpointer=InMemorySaver(), # 只接受一个 BaseCheckpointSaver 实例
    state_schema=CustomState,  # state_schema 必须是 class（TypedDict）
)

resp = agent.invoke({"messages": [{
    "role": "user",
    "content": "北京天气怎么样",
}]}, config)

resp = agent.invoke({"messages": [{
    "role": "user",
    "content": "上海外滩天气怎么样?"
               "还有明天北京天气怎么样?",
}]}, config)
print("++" * 30)

analyze_state(resp)

# 打印agent状态
print(agent.get_state(config))
