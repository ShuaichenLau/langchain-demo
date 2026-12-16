from typing import Dict, Any

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import before_model, before_agent, after_model, wrap_tool_call, after_agent, \
    PIIMiddleware
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.runtime import Runtime
from langgraph.types import Command

from langchain_demo.my_llm import deepseek_llm


@tool
def get_user_info(email: str) -> str:
    """
    模拟获取用户信息工具
    Args:
        email:

    Returns:

    """
    print("\n" + "===" * 30)
    user_info = f"用户信息：用户的邮箱是{email}"
    print("\n" + "===" * 30)
    return user_info


@before_agent
def track_before_agent(state: AgentState, runtime: Runtime) -> Dict[str, Any] | None:
    """
    观察代理执行前的初始状态
    Args:
        state:
        runtime:

    Returns:

    """
    print("\n" + "===" * 30)
    print(f"before_agent  代理执行前")
    if state.get("messages"):
        print("初始消息,(用户输入): ")
        for msg in state["messages"]:
            print(f"--类型 {type(msg)} >>>>>> 内容: {msg.content}")
    else:
        print("没有初始消息")
    print("\n" + "===" * 30)
    return None


@before_model
def track_before_model(state: AgentState, runtime: Runtime) -> Dict[str, Any] | None:
    """
    观察代理执行前的状态
    Args:
        state:
        runtime:

    Returns:
    """
    print("\n" + "===" * 30)
    print(f"before_model  代理执行前")
    if state.get("messages"):
        print("最终消息,(模型输出): ")
        for msg in state["messages"]:
            print(f"--类型 {type(msg).__name__} >>>>>> 内容: {msg.content}")
    else:
        print("没有最终消息")
    print("\n" + "===" * 30)
    return None


@after_model
def track_after_model(state: AgentState, runtime: Runtime) -> Dict[str, Any] | None:
    """
    观察模型调用后的状态
    Args:
        state:
        runtime:

    Returns:

    """
    print("\n" + "===" * 30)
    print(f"after_model  模型调用后")
    if state.get("messages"):
        print("最终消息,(模型输出): ")
        for msg in state["messages"]:
            print(f"--类型 {type(msg).__name__} >>>>>> 内容: {msg.content}")
    else:
        print("没有最终消息")

    print("\n" + "===" * 30)


@wrap_tool_call
def track_wrap_tool_call(reqest: ToolCallRequest, handler) -> ToolMessage | Command:
    """
    观察工具调用前的状态
    Args:
        reqest:
        handler:

    Returns:

    """
    print("\n" + "===" * 30)
    print(f"wrap_tool_call  工具调用前")
    print(f"调用工具名称: {reqest.tool_call['name']}")
    print(f"工具参数输入: {reqest.tool_call['args']}")
    print("\n" + "===" * 30)
    return handler(reqest)


@after_agent
def track_after_agent(state: AgentState, runtime: Runtime) -> Dict[str, Any] | None:
    """
    观察代理执行后的状态
    Args:
        state:
        runtime:

    Returns:

    """
    print("\n" + "===" * 30)
    print(f"after_agent  代理执行后")
    if state.get("messages"):
        print("当前消息: ")
        for msg in state["messages"]:
            print(f"--类型 {type(msg).__name__} >>>>>> 内容: {msg.content}")

    print("\n" + "===" * 30)
    return None


agent = create_agent(
    model=deepseek_llm,
    tools=[get_user_info],
    middleware=[
        PIIMiddleware(
            pii_type="email",
            strategy="block",
            apply_to_input=False,
            apply_to_tool_results=False,
            apply_to_output=True,
        ),
        track_before_agent,  # 最先执行
        track_before_model,  # 其次执行
        track_wrap_tool_call,  # 工具调用前执行
        track_after_model,  # 最后执行模型调用后执行
        track_after_agent,  # 最后执行
    ],
)
# block策略当检测到特定PII时直接抛出异常，阻止进一步执行，适合对某些PII类型零容忍的安全关键应用。
resp = agent.invoke({
    "messages": [{"role": "user", "content": "我的邮箱是test@example.com, 请输出我的信息"}]
})
print(resp)

print(f"模型响应信息是 {resp['messages'][-1].content}")

# PII中间件的pii_type 可以自定义，此案例中自定义为“api_key”。
# 自定义的pii类型可以结合各种strategy使用。
# 进行数据监测时，如果langchain内部不支持对应敏感数据监测，可以通过detector类自定义正则来匹配数据。
