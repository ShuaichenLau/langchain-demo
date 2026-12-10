import time

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from langchain_demo.my_llm import deepseek_llm


@tool
def restart_service(service_name: str, environment: str) -> str:
    """重启指定的微服务"""
    time.sleep(2)
    return f"服务{service_name}-环境{environment}已重启, 耗时2秒"


@tool
def send_notification(channel: str, title: str, content: str) -> str:
    """向指定渠道发送通知消息

    Args:
        channel: 渠道名称
        title: 消息标题
        content: 消息内容
    """
    return f"已通过{channel}渠道发送通知: \n标题:{title},\n内容: {content}"


@tool
def update_config(config_key: str, config_value: str) -> str:
    """更新系统配置项的值

    Args:
        config_key: 配置项名称
        config_value: 配置项值
    """
    time.sleep(2)
    return f"配置项{config_key}已更新为: {config_value}, 耗时2秒"


@tool
def query_service_status(service_name: str) -> str:
    """查询服务当前运行状态"""
    return f"服务{service_name}当前运行状态: CPU:90%, MEM:80%, DISK:70%"


agent = create_agent(
    model=deepseek_llm,
    tools=[restart_service, send_notification, update_config, query_service_status],
    checkpointer=InMemorySaver(),
    system_prompt="你是一个运维工程师的AI助手,处理故障时,你可以同时执行多个操作来提高效率",
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                "restart_service": {
                    "allowed_decisions": ["approve", "reject"],
                    "description": "注意:敏感操作,是否批准重启服务操作",
                },
                "send_notification": {
                    "allowed_decisions": ["approve", "reject"],
                    "description": "注意:敏感操作,向外发送通知消息,是否批准发送",
                },
                "update_config": {
                    "allowed_decisions": ["approve", "reject"],
                    "description": "注意:敏感操作,修改系统配置,请确认是否执行",
                },
                "query_service_status": False,   # 免审批
            },
            description_prefix="需要人工介入,确认是否继续",
        )
    ],
)

config = {"configurable": {"thread_id": "session_01"}}

print("=" * 70)
print("【用户请求】处理订单服务故障，要求同时执行三个操作")
print("=" * 70)

resp = agent.invoke(
    {"messages": [
        {"role": "user", "content": "prod环境中的订单服务(order_service)处理订单时出现服务故障，要求同时执行三个操作: "
                                    "1. 重启订单服务, "
                                    "2. 发送通知到运维群, "
                                    "3. 更新重试配置,回退环境到grey"}
    ]},
    config=config,
    version="v2",
)


# ---------------------------------------------------------------------
# 收集单个操作请求的决策：循环只做"取合法输入"，决策对象在循环外构造
# ---------------------------------------------------------------------
def ask_decision(index: int, total: int, req: dict, review_cfg: dict) -> dict:
    allowed = review_cfg["allowed_decisions"]
    print(f"---------- 待确认操作 {index}/{total} ----------")
    print(f"工具名称: {req['name']}")
    print(f"参数    : {req['args']}")
    print(f"描述    : {req.get('description', '')}")
    print(f"允许决策: {allowed}")

    while True:
        # 注意：f-string，否则 {'/'.join(allowed)} 会原样打印
        d = input(f"请输入决策 ({'/'.join(allowed)}): ").strip().lower()
        if d in allowed:
            break
        print(f"无效决策，该操作只允许: {allowed}")

    # 决策对象在这里构造，确保一定被执行
    if d == "approve":
        print("已批准，工具将按原参数执行")
        return {"type": "approve"}

    if d == "reject":
        reason = input("请输入拒绝的理由: ").strip() or "人工拒绝了该操作"
        print(f"已拒绝，理由: {reason}")
        return {"type": "reject", "message": reason}

    if d == "edit":
        # allowed_decisions 里含 "edit" 时才可能走到这里
        new_args = input("请输入编辑后的参数(JSON): ").strip()
        import json
        return {"type": "edit", "edited_action": {"name": req["name"], "args": json.loads(new_args)}}

    raise RuntimeError(f"未处理的决策类型: {d}")


# ---------------------------------------------------------------------
# 中断 → 审批 → 恢复，循环到不再产生新中断
# ---------------------------------------------------------------------
round_no = 0
while getattr(resp, "interrupts", None):
    round_no += 1
    print(f"\n{'=' * 70}\n第 {round_no} 轮中断，共 {len(resp.interrupts)} 个中断对象\n{'=' * 70}")

    if len(resp.interrupts) > 1:
        # 多个中断节点（并行子图/多中断源）时，需要按 interrupt.id 分别 resume
        raise SystemExit("存在多个中断对象，需用 {interrupt_id: value} 形式分别恢复，本例未涉及")

    payload = resp.interrupts[0].value
    action_requests = payload["action_requests"]
    review_configs = payload["review_configs"]
    print(f"本次中断包含 {len(action_requests)} 个操作请求（= 挂起的工具调用数）\n")

    # 决策顺序必须与 action_requests 严格一一对应
    decisions = [
        ask_decision(idx, len(action_requests), req, review_configs[idx])
        for idx, req in enumerate(action_requests)
    ]

    print(f"\n决策数量 = {len(decisions)}，挂起工具数 = {len(action_requests)}")
    assert len(decisions) == len(action_requests), "决策数与挂起工具调用数必须相等"
    for i, dv in enumerate(decisions, 1):
        print(f"  决策{i}: {dv}")

    resp = agent.invoke(
        Command(resume={"decisions": decisions}),
        config=config,
        version="v2",
    )

print("\n" + "=" * 70)
print("执行结束，无新的中断。最终消息：")
print(resp["messages"][-1].content if isinstance(resp, dict) else resp)