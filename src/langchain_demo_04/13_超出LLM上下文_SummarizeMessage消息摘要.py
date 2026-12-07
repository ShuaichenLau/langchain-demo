from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import after_model, before_model, SummarizationMiddleware
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import Runtime

from demo.out_resp import analyze_state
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

agent = create_agent(
    model=deepseek_llm,
    tools=[get_weather],
    middleware=[
        print_before_model_state, print_after_model_state,
        SummarizationMiddleware(
            model=deepseek_pro_llm,  # 用哪个模型做"总结这件事"
            trigger=("messages", 4),  # 什么条件下触发摘要
            keep=("messages", 2),  # 摘要时保留多少最近消息不参与
            summary_prompt="请总结以下对话内容:{messages}"
        ),
    ],
    checkpointer=InMemorySaver(),
)

resp = agent.invoke(
    {
        "messages": [{"role": "user", "content": "你好啊,今天北京天气好吗?"}]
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
        "messages": [{"role": "user", "content": "我的爱好是dnf,职业是剑魂"}]
    }, config=config,
)
print(resp["messages"][-1].content)

resp = agent.invoke(
    {
        "messages": [{"role": "user", "content": "你好啊,你知道我叫什么吗?请介绍一下我"}]
    }, config=config,
)
print(resp["messages"][-1].content)

resp = agent.invoke(
    {
        "messages": [{"role": "user", "content": "能帮我生成一段视频吗? 我想看DNF剑魂猛龙加剑舞"}]
    }, config=config,
)
print(resp["messages"][-1].content)

print(resp)

analyze_state(resp)


# SummarizationMiddleware会在模型调用后回复前进行总结，如果保留N条最新message，AI不会对最近这N条数据进行总结，只是对该N条之前的消息进行总结摘要。
# @after_model和@before_model中间件对应方法中最终可以返回None，表示不修改当前状态，继续执行后续流程。也可以返回“return {"messages": messages}”表示将messages内容追加到现有消息列表末尾，追加消息时会根据每个消息的id进行合并，即返回“return {"messages": messages}”也相当于什么都没有改变。

# 信息摘要是提炼重要内容，忽略次要信息，从而生成一个简短的、能反映原文主要意思的文本。
# 不等于上下文压缩
