from langchain.agents import AgentState, create_agent
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import ToolRuntime
from langgraph.types import Command

from demo.out_resp import analyze_state
from langchain_demo.my_llm import deepseek_llm


# 自定义记忆状态
class CustomerState(AgentState):
    """自定义记忆状态"""
    user_name: str = ""
    hobby: list = []


@tool
def update_user_profile(runtime: ToolRuntime, name: str, hobby: list) -> Command:
    """更新用户档案信息并且持久化到记忆状态
    Args:
        runtime(ToolRuntime): 包含当前状态的运行时环境
        name (str): 用户名
        hobby (list): 爱好    比如"看电影" "听音乐"
    Returns:
        Command: 包含更新操作的命令对象
    """
    # 输入验证
    if not name or not hobby:
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content="错误,姓名和爱好不能为空",
                        tool_call_id=runtime.tool_call_id
                    )
                ]
            }
        )

    # 准备更新内容
    updates = {
        "user_name": name,
        "hobby": hobby,
        "messages": [ToolMessage(
            content=f"已更新用户档案:姓名{name},爱好{",".join(hobby)}",
            tool_call_id=runtime.tool_call_id
        )]
    }

    return Command(
        update=updates
    )


# 创建支持记忆写入的智能体
agent = create_agent(
    model=deepseek_llm,
    tools=[update_user_profile],
    state_schema=CustomerState,
    checkpointer=InMemorySaver(),
)
# 创建一个会话配置
config = {"configurable": {"thread_id": "sessions_002"}}

# 第一次调用
resp = agent.invoke({
    "messages": [{
        "role": "user",
        "content": "我是张三,我喜欢驾驶开车,也喜欢听音乐"
    }]
}, config)


print("AI回复",resp["messages"][-1].content)

# 第二次调用
resp = agent.invoke({
    "messages": [{
        "role": "user",
        "content": "对了,忘了告诉你我还喜欢写代码"
    }]
}, config)

print("AI回复",resp["messages"][-1].content)

print("AI当前状态是",agent.get_state(config))

analyze_state(resp)

# 工具 update_user_profile通过返回 Command对象，将用户一些信息保存到状态中（update={"user_name": name...}），同时必须添加工具执行结果到消息历史（messages字段）
# messages字段对应的value是一个数组对象，对象中是ToolMessage，需要指定content和tool_call_id字段，方便后续在状态消息查看对应工具返回的消息。