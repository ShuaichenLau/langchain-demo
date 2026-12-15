from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from langchain_demo.my_llm import deepseek_pro_llm


@tool
def send_broadcast(message: str) -> str:
    """发送全员广播通知"""
    return f"已发送:{message} 广播"


@tool
def send_email(content: str) -> str:
    """发送邮件"""
    return f"已发送邮件,内容:{content} "


@tool
def get_weather(city: str) -> str:
    """查询天气"""
    return f"{city} 天气是晴天, 温度25度"


agent = create_agent(
    model=deepseek_pro_llm,
    tools=[send_broadcast, send_email, get_weather],
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                "send_broadcast": {"allowed_decisions": ["approve", "reject"]},
                "send_email": {"allowed_decisions": ["approve", "reject"]},
                "get_weather": False
            },
            description_prefix="人工介入,请输入以下操作",
        ),
    ],
    checkpointer=InMemorySaver(),
    system_prompt="你是一个助手,可以查询天气,发送广播,发送邮件"
)

config = {"configurable": {"thread_id": "session_009"}}

while True:
    try:
        user_input = input("请输入用户输入: ")

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit", "退出", "q"):
            print("退出程序")
            break

        next_input = {"messages": [{"role": "user", "content": user_input}]}

        while True:
            print("[Agent 回复]: =====", end="", flush=True)
            Interrupted = False

            for chunk in agent.stream(
                    next_input,
                    config=config,
                    stream_mode=["updates", "messages"],
                    version="v2",
            ):
                if chunk["type"] == "messages":
                    token_data = chunk["data"]
                    token_chunk = token_data[0]
                    if token_chunk.content:
                        print(token_chunk.content, end="", flush=True)
                elif chunk["type"] == "updates":
                    update_data = chunk["data"]
                    if "__interrupt__" in update_data:
                        Interrupted = True
                        print("===" * 60)
                        print(f"Agent中断, 等待人工确认回复")
                        print("===" * 60)

                        # 提取中断详情
                        interrupt_raw = update_data["__interrupt__"]
                        action_requests = interrupt_raw[0].value["action_requests"]
                        review_configs = interrupt_raw[0].value["review_configs"]

                        print(f"\n 本次中断包含{len(action_requests)} 个待审批操作")
                        for i, req in enumerate(action_requests):
                            cfg = review_configs[i]
                            print(f"[{i}] {req['name']} | 参数:{req['args']} | 允许操作:{cfg['allowed_decisions']}")

                        decisions = []
                        for i, req in enumerate(action_requests):
                            cfg = review_configs[i]
                            allowed = cfg["allowed_decisions"]

                            print(f"\n 操作[{i}]: 工具:{req['name']} ====")
                            while True:
                                decision = input(f"  >>>请输入决策 ({'/'.join(allowed)}): ").strip().lower()
                                if decision in allowed:
                                    break
                                else:
                                    print(f"  >>>只允许输入 {allowed}")

                            if decision in ("approve", "yes", "y"):
                                decisions.append({"type": "approve"})
                                print(f" 已经批准,按照原参数执行")
                            elif decision in ("reject", "no", "n"):
                                reason = input(f"  拒绝原因: ").strip() or "操作被人工拒绝"
                                decisions.append({"type": "reject", "message": reason})
                                print(f" 已经拒绝,将跳过此操作")

                        print(f"\n 提交决策:{decisions}")
                        next_input = Command(resume={"decisions": decisions})
                        break

            if not Interrupted:
                print()
                break
            else:
                print(f"\n Agent 正在恢复执行")
    except Exception as e:
        print(f"\n 调用过程中出现异常: {e}")
