from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from langchain_demo.my_llm import deepseek_llm


@tool
def read_file(file_path: str) -> str:
    """读取指定文件内容"""
    return f"{file_path}的文件内容已读取"  # 这里只是个示例，实际应用中需要读取文件内容


@tool
def write_file(file_path: str) -> str:
    """向指定文件写入数据"""
    return f"文件{file_path}已写入"


@tool
def delete_file(file_path: str) -> str:
    """删除指定文件"""
    return f"文件{file_path}已删除"


agent = create_agent(
    model=deepseek_llm,
    tools=[read_file, delete_file, write_file],
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                "read_file": False,
                "write_file": {"allowed_decisions": ["approve", "reject"]},
                "delete_file": {"allowed_decisions": ["approve", "reject"], "description": "是否确认删除文件"},
            }
        )
    ],
    checkpointer=InMemorySaver(),
    system_prompt="你是一个智能助手，可以回答用户问题。"
)

config = {"configurable": {"thread_id": "session_006"}}

resp = agent.invoke(
    {"messages": [
        {"role": "user", "content": "首先读取文件a.txt,然后向a.txt文件写入helloWorld, 最后再给我删除这个文件"}]},
    config,
    version="v2",
)

print("resp", resp)

# 检查查看是否触发中断
if resp.interrupts:
    req = resp.interrupts[0].value["action_requests"][0]
    print("req===", req)
    print("\n" + "=" * 60)
    print(f"agent 已暂停 等待人工确认中")
    print("\n" + "=" * 60)
    print("待确认操作: ", req['name'])
    print("参数: ", req['args'])
    print("描述: ", req['description'])
else:
    print(f"agent 回复 :{resp.value['messages'][-1].content}")

# analyze_state(resp)
print(resp.value["messages"][-1].content)

resp1 = agent.invoke(
    Command(
        resume={
            "decisions": [{"type": "approve"}]
        }
    ),
    config,
    version="v2"
)

# 检查查看是否触发中断
if resp1.interrupts:
    req = resp1.interrupts[0].value["action_requests"][0]
    print("req===", req)
    print("\n" + "=" * 60)
    print(f"agent 已暂停 等待人工确认中")
    print("\n" + "=" * 60)
    print("待确认操作: ", req['name'])
    print("参数: ", req['args'])
    print("描述: ", req['description'])
else:
    print(f"agent 回复 :{resp.value['messages'][-1].content}")

print(resp1.value["messages"][-1].content)

resp2 = agent.invoke(
    Command(
        resume={
            "decisions": [
                {
                    "type": "reject",
                    "messages": "后悔了,我不想删除了"
                }
            ]
        }
    ),
    config,
    version="v2"
)


# 检查查看是否触发中断
if resp2.interrupts:
    req = resp2.interrupts[0].value["action_requests"][0]
    print("req===", req)
    print("\n" + "=" * 60)
    print(f"agent 已暂停 等待人工确认中")
    print("\n" + "=" * 60)
    print("待确认操作: ", req['name'])
    print("参数: ", req['args'])
    print("描述: ", req['description'])
else:
    print(f"agent 回复 :{resp.value['messages'][-1].content}")

print(resp2.value["messages"][-1].content)
