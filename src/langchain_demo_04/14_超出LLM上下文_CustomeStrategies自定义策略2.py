from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import after_model, before_model
from langchain_core.messages import ToolMessage, SystemMessage, RemoveMessage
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
def custom_summarizer(state: AgentState, runtime: Runtime) -> dict | None:
    """自定义摘要逻辑,保留最近N条消息,并对N条消息前的所有消息进行摘要
    最后保留的最近N条消息中要保证包含完整调用工具链
    """
    print("当前after_model_state ：", state)
    messages = state["messages"]
    # 触发摘要的阈值
    threshold = 5
    # 保留最近的N条消息
    max_retain = 2

    if len(messages) <= threshold:
        return None

    recent_messages = messages[-max_retain:]
    # 遍历最近保留N条消息,判断第1条消息是否是ToolMessage,
    # 如果是那么多往前保留1条消息,知道第一条消息不是ToolMessage为止
    while True:
        if isinstance(recent_messages[0], ToolMessage):
            max_retain += 1
            recent_messages = messages[-max_retain:]
        else:
            # 如果第一条不是toolMessage就跳出循环
            break
    # 保留最近N条消息前的所有消息
    early_messages = messages[:-max_retain]

    # 准备摘要提示
    summary_prompt = f"""
    请将以下对话内容总结成一段简介的摘要,保留重要信息和细节:
    对话历史:
    {"".join([f"{msg.type}: {msg.content}" for msg in early_messages])}
    摘要要求:
    1.保留人物,地点,组织名称
    2.保留主要对话内容
    3.保留关键细节和上下文
    4.避免冗长,保持简洁
    5.使用中文总结,且长度不可超过200字
    """

    try:
        summary_resp = deepseek_pro_llm.invoke(summary_prompt)
        summary_content = f"对话摘要:{summary_resp.content}"

        # 创建摘要消息
        summary_message = SystemMessage(content=summary_content)

        new_messages = [summary_message] + recent_messages
        return {"messages": [
            RemoveMessage(id=REMOVE_ALL_MESSAGES),
            *new_messages  # 把一个列表里的元素"摊开"成一个个独立的元素。
        ]}
    except Exception as e:
        print(f"摘要生成失败: {e}")
        return None


config = {"configurable": {"thread_id": "session_id_00001"}}
agent = create_agent(model=deepseek_llm, tools=[get_weather], middleware=[print_before_model_state, custom_summarizer],
                     checkpointer=InMemorySaver(), )
# 模拟对话
response1 = agent.invoke({"messages": [{"role": "user", "content": "你好，我是张三"}], }, config=config)
print(response1["messages"][-1].content)
print("***" * 20)
response2 = agent.invoke({"messages": [{"role": "user", "content": "今天北京天气好吗？"}]}, config=config)
print(response2["messages"][-1].content)
print("***" * 20)
response3 = agent.invoke({"messages": [{"role": "user", "content": "我的名字叫什么？"}]}, config=config)
print(response3["messages"][-1].content)
