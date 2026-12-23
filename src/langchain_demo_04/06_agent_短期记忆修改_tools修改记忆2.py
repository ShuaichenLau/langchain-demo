import datetime
from typing import Optional

from langchain.agents import create_agent, AgentState
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from demo.out_resp import analyze_state
from langchain_demo.my_llm import deepseek_llm


@tool
def get_current_time()->str:
    """
    获取当前系统时间
    Returns:

    """
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# 多轮槽位填充（订票）
class BookingState(AgentState):
    """订票任务的槽位"""
    origin: Optional[str]
    destination: Optional[str]
    date: Optional[str]
    passengers: Optional[int]


agent = create_agent(
    model=deepseek_llm,
    tools=[get_current_time],
    state_schema=BookingState,
    checkpointer=InMemorySaver(),
    system_prompt=(
        "你是订票助手。请把用户提供的信息补充到槽位中。"
        "每次对话时，请调用get_current_time工具获取当前时间。"
        "槽位：origin 出发地、destination 目的地、date 日期、passengers 人数。"
        "每次回答前，先说明当前已收集的槽位和还缺什么。"
    ),
)

config = {"configurable": {"thread_id": "booking_001"}}

# 第 1 轮：只说了出发地
resp = agent.invoke({"messages": [{"role": "user", "content": "我想从北京出发"}],
              "origin": "北京"}, config=config)

# 第 2 轮：说目的地
resp = agent.invoke({"messages": [{"role": "user", "content": "去上海"}],
              "destination": "上海"}, config=config)

# 第 3 轮：说日期和人数
# 需要通过MCP获取当前系统时间
resp = agent.invoke({"messages": [{"role": "user", "content": "下周三，两个人"}],
              "date": "下周三", "passengers": 2}, config=config)

# 第 4 轮：改约时间明天就出发
resp = agent.invoke({"messages": [{"role": "user", "content": "我们两个人要改约明天出发"}],
              "date": "明天", "passengers": 2}, config=config)


# 随时查看槽位收集进度
st = agent.get_state(config)
print(st.values.get("origin"), st.values.get("destination"),
      st.values.get("date"), st.values.get("passengers"))

analyze_state(resp)
