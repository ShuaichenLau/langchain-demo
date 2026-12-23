from dataclasses import dataclass

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import before_model
from langchain_core.tools import tool
from langgraph.runtime import Runtime

from langchain_demo.my_llm import deepseek_llm


@dataclass
class Context:
    user_name:str

@tool
def get_current_time() ->str:
    """
    获取当前系统时间.当用户询问时间时使用.
    Returns:

    """
    from datetime import datetime
    return f"当前时间是 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"

@before_model
def auth_gate(state:AgentState,runtime:Runtime)->dict|None:
    server_info = runtime.server_info
    exec_info = runtime.execution_info
    print(f"server_info: {server_info}")
    print(f"exec_info: {exec_info}")
    return None

agent = create_agent(
    model=deepseek_llm,
    tools=[get_current_time],
    middleware=[auth_gate],
    context_schema=Context,
    system_prompt="你是一个助手,可以帮助用户查询时间."
)

print(f"===================================================================")

config = {"configurable":{"thread_id":"sessions_00123"}}

result = agent.invoke(
    {"messages":[{"role":"user","content":"现在几点了"}]},
    context=Context(user_name="张三"),
    config=config)


print(f"result 最终回复{result["messages"][-1].content}")




# Execution Info（执行信息）：包含当前执行的task_id（任务ID）、thread_id（session会话ID）、run_id（运行 ID）等信息，这些信息在日志追踪、错误排查和多轮对话管理中非常实用。
# Server Info（服务端信息）：仅在Agent部署到LangGraph Server后可用，包含assistant_id（Assistant ID）、graph_id（图 ID）、以及user（认证用户信息，如 user.identity），在本地开发环境中，runtime.server_info的值为None。








