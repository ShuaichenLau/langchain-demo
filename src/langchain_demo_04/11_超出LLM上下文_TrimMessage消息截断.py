from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import before_model
from langchain_core.messages import RemoveMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import Runtime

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


@before_model
def trim_message(state: AgentState, runtime: Runtime) -> dict :
    messages = state["messages"]
    if len(messages) > 5:
        # 保留最后3条消息
        retain_msg_count = 3

        # 如果倒数第三条消息是工具消息，则保留两条消息
        if messages[-retain_msg_count].type == "tool":
            retain_msg_count=2
        # 要删除的消息
        print("删除的消息是 : ", messages[:-retain_msg_count])

        # 删除消息
        return {"messages": [RemoveMessage(id=msg.id) for msg in messages[:retain_msg_count]]}
    return None

config = {"configurable": {"thread_id": "session_id_00001"}}

agent = create_agent(
    model=deepseek_llm,
    tools=[get_weather],
    middleware=[trim_message],
    checkpointer=InMemorySaver(),
)

# 第一次调用 传入context和初始state
response1 = agent.invoke({"messages": [{"role": "user", "content": "你好，我是张三"}]}, config=config)
print(response1["messages"][-1].content)
print("***"*20)
response2 = agent.invoke({"messages": [{"role": "user", "content": "今天北京天气好吗？"}]}, config=config)
print(response2["messages"][-1].content)
print("***"*20)
response3 = agent.invoke({"messages": [{"role": "user", "content": "上海天气怎么样？"}]}, config=config)
print(response3["messages"][-1].content)
print("***"*20)
final_response = agent.invoke({"messages": [{"role": "user", "content": "我的名字叫什么？"}]}, config=config)
print(final_response["messages"][-1].content)


# @before_model中间件标记的函数在调用大模型前执行。trim_messages方法返回修改后的消息列表，消息格式为“{"messages": [...]}”
# 一次对话中可能会多次调用“trim_messages”方法，因为涉及到调用工具，会调用多次大模型，只要调用大模型就会调用“trim_messages”方法。
# trim_messages方法中当消息数超过5个时，只保留最后的3条消息，如果最后的3条消息中包含ToolMessage，那么只保留最后的2条消息，因为最后一条消息一定是HumanMessage，倒数第二条消息一定是AIMessage，这样避免保留ToolMessage，避免截断工具调用链,破坏对话逻辑从而报错。
# messages[:-retain_msg_count] 表示从当前消息列表 messages中截取除最后 retain_msg_count条之外的所有消息。例如：总消息数为 10 条且 retain_msg_count=3，则messages[:-retain_msg_count] 表示截取前 7 条（messages[0:7]）
# [RemoveMessage(id=msg.id) for msg in ...]中RemoveMessage是 LangChain提供的特殊消息类型，用于标记需删除的消息。这里是对截取到的每条消息，生成一个 RemoveMessage对象，记录需要删除的消息ID。
