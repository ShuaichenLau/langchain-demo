from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import after_model
from langchain_core.messages import RemoveMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.prebuilt import ToolRuntime
from langgraph.runtime import Runtime
from langgraph.types import Command

from demo.out_resp import analyze_state
from langchain_demo.my_llm import deepseek_llm


# Trim Messages（消息截断）是在调用大模型前可以保留最近N条消息，删除旧的消息内容，例如当对话消息数（HumangMessage+AIMessage+ToolMessage）超过一定条数后，只保留最近3条消息。
# Agent中消息截断需要通过@before_model中间件实现，@before_model中间件可以在模型调用前预处理Agent的状态（如消息历史），例如修剪过长的消息历史（避免超出 LLM 的上下文窗口）、过滤无关信息等。
# @before_model中间件原理是通过标记一个函数为模型前置处理器，在调用LLM前，执行该函数，该函数接收当前状态（state）和运行时上下文（runtime），并返回修改后的状态（如修剪后的消息列表）。
# Trim Message（消息截断）方案适用于实时性要求高、早期对话信息价值低的场景，例如：实时聊天机器人。
# 如下案例中，创建@before_model中间件 trim_messages，用于保留最近的 3 轮消息（避免消息历史过长，超出 LLM 的上下文窗口）。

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


@tool
def update_delete_history_state(runtime: ToolRuntime, delete_history: bool) -> Command:
    """是否清空聊天历史记录
    Args:
        delete_history: 是否清空聊天历史记录
    Returns:
        Command: 包含更新状态的命令
    """
    updates = {
        "delete_history": delete_history,
        "messages": [
            ToolMessage(
                content=f"已更新删除聊天历史记录状态:{delete_history}",
                tool_call_id=runtime.tool_call_id,
            )
        ]
    }
    return Command(update=updates)


# 只要调用完大模型后就会执行@after_model中间件对应的函数delete_messages。
# 清空历史聊天记录时，“{"messages":[RemoveMessage(id=REMOVE_ALL_MESSAGES)]}”效果等效于“{"messages": [RemoveMessage(id=m.id) for m in state["messages"]]}”，都是清空所有消息。“REMOVE_ALL_MESSAGES”是 LangGraph 提供的特殊消息标识符，用于指示删除所有历史消息。其底层实现会触发状态管理模块的清空逻辑，而非逐条删除，彻底清空所有消息时，推荐使用 REMOVE_ALL_MESSAGES，效率高。
# after_model中删除所有消息后，为了避免回复错误，最后添加一条AIMessage回复，同时设置“delete_history”为False。
@after_model
def delete_messages(state: AgentState, runtime: Runtime) -> dict:
    print("当前state:", state)
    delete_history = state.get("delete_history")
    if delete_history:
        return {
            "delete_history": False,
            "messages": [
                RemoveMessage(id=REMOVE_ALL_MESSAGES),
                AIMessage(content="已删除所有消息,现在我们的对话将从新开始,有什么其他的我可以帮助你的么?")
            ]
        }
    return None


class CustomState(AgentState):
    delete_history: bool


config = {"configurable": {"thread_id": "session_id_00001"}}

agent = create_agent(
    model=deepseek_llm,
    tools=[get_weather, update_delete_history_state],
    middleware=[delete_messages],
    state_schema=CustomState,
    checkpointer=InMemorySaver(),
)

resp = agent.invoke(
    {
        "messages": [{"role": "user", "content": "你好啊,今天北京天气好吗?"}],
        "delete_history": False
    }, config=config,
)

print(resp["messages"][-1].content)

resp = agent.invoke(
    {
        "messages": [{"role": "user", "content": "你好啊,我叫张三"}]
    }, config=config,
)
print(resp["messages"][-1].content)

resp = agent.invoke(
    {
        "messages": [{"role": "user", "content": "你好啊,你知道我叫张三吗?"}]
    }, config=config,
)
print(resp["messages"][-1].content)

resp = agent.invoke(
    {
        "messages": [{"role": "user", "content": "我们从新开始聊天吧.删除以前的对话历史"}]
    }, config=config,
)
print(resp["messages"][-1].content)

resp = agent.invoke(
    {
        "messages": [{"role": "user", "content": "你好啊,你知道我叫什么吗?"}]
    }, config=config,
)
print(resp["messages"][-1].content)

analyze_state(resp)
