from typing import Any, Dict

from langchain.agents import create_agent, AgentState
from langchain.agents.middleware import before_model
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.mysql.pymysql import PyMySQLSaver
from langgraph.runtime import Runtime

from demo.out_resp import analyze_state
from langchain_demo.my_llm import deepseek_llm

# 配置mysql连接  tunnel
DB_URI = "mysql+pymysql://root:root@127.0.0.1:13306/langchain_db?charset=utf8mb4"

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


class CustomState(AgentState):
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


config = {"configurable": {"thread_id": "session_003"}}


# 生产环境配置
with PyMySQLSaver.from_conn_string(DB_URI) as checkpointer:
    # 自动创建数据库和表(首次运行)
    checkpointer.setup()

    agent = create_agent(
        model=deepseek_llm,
        middleware=[manage_state],
        tools=[get_weather],
        checkpointer=checkpointer,
        state_schema=CustomState, #state_schema 必须是 class（TypedDict）
    )

    resp = agent.invoke({"messages": [{
        "role": "user",
        "content": "北京天气怎么样",
    }]}, config)

    resp = agent.invoke({"messages": [{
        "role": "user",
        "content": "上海外滩天气怎么样?",
    }]}, config)
    print("++" * 30)

    analyze_state(resp)

    # 打印agent状态
    print(agent.get_state(config))
