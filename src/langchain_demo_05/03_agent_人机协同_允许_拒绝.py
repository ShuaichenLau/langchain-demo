from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from langchain_demo.my_llm import deepseek_llm


@tool
def query_user_info(user_id: str) -> str:
    """查询用户基本信息"""
    return f"用户{user_id} 共有订单10笔,账户余额为1000元"


@tool
def delete_user_info(user_id: str) -> str:
    """删除用户数据信息"""
    return f"用户{user_id}的信息已删除"


agent = create_agent(
    model=deepseek_llm,
    tools=[query_user_info, delete_user_info],
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                "query_user_info": False,
                "delete_user_info": {
                    "allowed_decisions": ["approve", "reject"],
                    "description": "是否确认删除用户信息"
                }
            },
            description_prefix="消息中断,需要人工介入"
        )
    ],
    checkpointer=InMemorySaver(),
    system_prompt="你是用户数据管理员，当删除用户数据时，" "首先调用query_user_info工具查询用户信息，" "再调用delete_user_info工具来删除用户数据。"
)

config = {"configurable": {"thread_id": "session_008"}}

print("=" * 60)
print("请求 删除用户 user1 的所有数据记录")
print("=" * 60)

resp = agent.invoke(
    {"messages": [{"role": "user", "content": "删除用户 user1 的所有数据记录"}]},
    config,
    version="v2"
)

if resp.interrupts:
    print("中断原因:", resp.interrupts[0].value.get("action_requests"))
    print("触发中断: resp.interrupts", resp.interrupts)

    req = resp.interrupts[0].value["action_requests"][0]
    print(f"agent暂停 申请操作: 待调用工具: {req['name']}, 参数: {req['args']}, 中断描述: {req['description']}")

    allowed_decisions = resp.interrupts[0].value["review_configs"][0]["allowed_decisions"]
    print("允许的决策:", allowed_decisions)

    while True:
        decision = input("请输入决策 (approve/reject): ") #Python 没有"块级作用域" 所以循环后还能访问
        if decision in allowed_decisions:
            break
        else:
            print("无效的决策，请重新输入")

    # Python 的 if / for / while / try / with 里面定义的变量，出了块还是存在 —— 因为它们不创建作用域。
    if decision == "approve":
        print("已批准删除用户信息")
        resume_cmd = Command(resume={"decisions":[{"type":"approve"}]})
    elif decision == "reject":
        print("已拒绝删除用户信息")
        reason = input("请输入拒绝的理由: ")
        resume_cmd = Command(resume={"decisions":[{"type":"reject", "message":f"用户拒绝了该操作,原因是{reason}"}]})
    else:
        print("未知决策类型, 无法处理")

    resp1 = agent.invoke(resume_cmd,config,version="v2")
    print("agent继续执行, resp1结果是:", resp1.value["messages"][-1].content)

else:
    print("未触发中断,agent继续执行")
    print(f"agent回复: {resp.value['messages'][-1].content}")

