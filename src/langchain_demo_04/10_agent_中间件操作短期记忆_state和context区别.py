from typing import Any

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import after_model
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import ToolRuntime
from langgraph.runtime import Runtime

from demo.out_resp import analyze_state
from langchain_demo.my_llm import deepseek_llm


# 第一次调用Agent时，可以在工具/中间件中获取到状态和Context上下文信息，
# 但是第二次调用Agent时，没有传入State和Context时，State状态值会从checkpointer中读取，但是Context上下文的值并不由checkpointer保存，
# 所以这里我们在第一次进行Agent对话时，在after_modol中间件中将Context上下文的值获取到后设置到State中，
# 这样后续Agent调用多次时，都可以获取到最开始传入的State和Context的值。


# 1.定义stateSchema, 用户存储在会话中动态变化的信息
class ConversationState(AgentState):
    """状态:绘画中的动态记忆"""
    user_name: str  # 用户名称
    channel: str  # 渠道名称
    call_llm_count: int  # 大模型调用次数


@tool
def get_weather(city: str, runtime: ToolRuntime) -> str:
    """
    获取指定城市的天气,返回天气信息
    Args:
        city(str):要查询天气的城市名称
        runtime(str):langchain运行时对象,用于访问状态和上下文.
        这是一个""隐藏参数",LLM不会直接看到,但工具函数可以使用
    Returns:
        str:包含天气信息的字符串
    """
    context = runtime.context
    state = runtime.state
    if context:
        user_name = context.get("user_name", "未知用户")
        channel = context.get("channel", "未知渠道")
        print(f"[get_weather] 获取上下文: 用户:{user_name}, 来自渠道:{channel}")
    else:
        user_name = state.get("user_name", "未知用户")
        channel = state.get("channel", "未知渠道")
        print(f"[get_weather] 获取状态: 用户:{user_name}, 来自渠道:{channel}")

    current_call_llm_count = state.get("call_llm_count", 0)
    print(f"[get_weather] 当前到状态,大模型调用次数: {current_call_llm_count}")
    print(f"[get_weather] 天气信息: {city}的天气是晴天")
    return f"{city}的天气是晴天"


# 大模型调用报错,不会触发中间件my_middleware
@after_model
def my_middleware(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    """中间件,在模型调用后执行
    1.读取上下文和状态
    2.更新状态(如:用户名称、渠道、大模型调用次数)
    """
    context = runtime.context

    if context:
        user_name = context.get("user_name", "未知用户")
        channel = context.get("channel", "未知渠道")
        print(f"[my_middleware] 获取上下文: 用户:{user_name}, 来自渠道:{channel}")
    else:
        user_name = state.get("user_name", "未知用户")
        channel = state.get("channel", "未知渠道")
        print(f"[my_middleware] 获取状态: 用户:{user_name}, 来自渠道:{channel}")

    call_llm_count = state.get("call_llm_count", 0)
    print(f"[my_middleware] 当前大模型调用次数: {call_llm_count}")
    # 每调用LLM一次,调用次数加一
    current_llm_call_count = call_llm_count + 1

    return {
        "user_name": user_name,
        "channel": channel,
        "call_llm_count": current_llm_call_count
    }


config = {"configurable": {"thread_id": "session_id_00001"}}

agent = create_agent(
    model=deepseek_llm,
    tools=[get_weather],
    middleware=[my_middleware],
    checkpointer=InMemorySaver(),
    state_schema=ConversationState,
    # context_schema=ConversationState,
)

# 第一次调用 传入context和初始state
resp = agent.invoke(
    {"messages": [{
        "role": "user",
        "content": "北京天气如何?"
    }],
        "call_llm_count": 0,
    }, config,
    context={
        "user_name": "张三",
        "channel": "app"
    }
)

print(resp["messages"][-1].content)
print("当前完整状态:", agent.get_state(config))

# 第二次调用 不穿初始状态state和上下文
print("==================================第二次调用==================================")
resp = agent.invoke(
    {"messages": [{
        "role": "user",
        "content": "上海?"
    }]},
    config
)

print(resp["messages"][-1].content)
print("当前完整状态:", agent.get_state(config))

analyze_state(resp)

# 调用Agent传入的Context上下文为了保证后续调用Agent能获取到，可以在工具或者中间件中获取到上下文后设置在状态中。
# 定义state_chema时，一定要将状态中的变量指定全，否则可能一些变量无法正常保存在状态中。
# Context上下文如果是Pydantic类型，可以在创建Agent时指定context_schema指定类型
