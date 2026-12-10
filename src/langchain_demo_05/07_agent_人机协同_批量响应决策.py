import time

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from langchain_demo.my_llm import zenmux_gemini_llm, zenmux_chatgpt_llm

# https://cloud.fynote.com/share/d/HzIbcRwz#6-4-2-5--%E6%89%B9%E9%87%8F%E5%93%8D%E5%BA%94%E5%86%B3%E7%AD%96_79

# 每个工具中断都需要一个独立的决策，且决策的顺序必须与中断请求中的操作顺序一致。


# 模拟用户报告订单服务故障，Agent调用多个工具进行重启订单服务、发送通知到运维群、更新重试配置操作。该案例中Agent在一次响应中调用多个工具，全部触发 HITL 中断，人工逐个审批后，通过一一对应的决策列表恢复执行。

# 别名 → 规范决策值的映射（可按需扩充）
DECISION_ALIASES = {
    "approve": "approve", "a": "approve", "yes": "approve", "y": "approve", "ok": "approve",
    "reject": "reject", "r": "reject", "no": "reject", "n": "reject",
    "edit": "edit", "e": "edit",
}


@tool
def restart_service(service_name: str, environment: str) -> str:
    """
    重启指定的微服务
    """
    time.sleep(0.2)
    return f"服务{service_name}-环境{environment}已重启, 耗时2秒"


@tool
def send_notification(channel: str, title: str, content: str) -> str:
    """
    向指定渠道发送通知消息
    Args:
        channel: 渠道名称
        title: 消息标题
        content: 消息内容
    """
    return f"已通过{channel}渠道发送通知: \n标题:{title},\n内容: {content}"


@tool
def update_config(config_key: str, config_value: str) -> str:
    """
    更新系统配置项的值
    Args:
        config_key: 配置项名称
        config_value: 配置项值
    """
    time.sleep(0.2)
    return f"配置项{config_key}已更新为: {config_value}, 耗时2秒"


@tool
def query_service_status(service_name: str) -> str:
    """
    查询服务当前运行状态
    Args:
        service_name: 服务名称

    Returns:

    """
    return f"服务{service_name}当前运行状态: CPU:90%, MEM:80%, DISK:70%"


agent = create_agent(
    # model=deepseek_llm,
    model=zenmux_chatgpt_llm,
    # model=zenmux_gemini_llm,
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
                "query_service_status": False,
            },
            description_prefix="需要人工介入,确认是否继续",
        )
    ]
)
# =====================================================================
#  3. 运行：触发多工具同时中断
# =====================================================================
#
config = {"configurable": {"thread_id": "session_01"}}

print("=" * 70)
print("【用户请求】处理订单服务故障，要求同时执行三个操作")
print("=" * 70)

resp = agent.invoke(
    {"messages": [
        {"role": "user", "content": "prod环境中的订单服务(order_service)处理订单时出现服务故障，要求同时执行三个操作: "
                                    "1. 重启订单服务, "
                                    "2. 发送通知到运维群, "
                                    "3. 更新重试配置,回退环境到grey"
         }
    ]},
    config=config,
    version="v2",
)

if resp.interrupts:
    print("触发中断，resp:", resp.interrupts)
    Interrupted_data = resp.interrupts[0].value
    action_requests = Interrupted_data["action_requests"]
    review_configs = Interrupted_data["review_configs"]
    print(f"agent智能体触发中断, 本次中断包含{len(action_requests)}个操作请求，\n")
    for i, req in enumerate(action_requests):
        print(f"==========================================================")
        print(f"操作请求{i + 1}:", req)
        print(f"工具名称: {req['name']}")
        print(f"参数: {req['args']}")
        print(f"允许决策_review_configs: {review_configs[i]['allowed_decisions']}")
        print(f"描述: {req['description']}")
        print(f"==========================================================")

        # =====================================================================
        # 4. 人工逐个确认 —— 决策顺序必须与 action_requests 一致
        # =====================================================================
        print(f"人工确认 对每个操作逐一作出决策")

    decisions = []
    for i, req in enumerate(action_requests):
        print(f"正在确认的操作 {i + 1}: {req['name']} *********")
        print(f"参数: {req['args']}")
        allowed = review_configs[i]['allowed_decisions']
        while True:
            d = input(f"请输入决策 ({'/'.join(allowed)}):  ").strip().lower()
            d = DECISION_ALIASES.get(d)  #归一化
            if d is not None and d in allowed:
                break
            print(f"无效决策,该操作只允许:{allowed}")

        if d == "approve":
            decisions.append({"type": "approve"})
            print(f"已经批准 工具将按照原有参数执行")
        elif d == "reject":
            reason = input("请输入拒绝的理由:  ").strip()
            if not reason:
                print("人工拒绝了该操作")
            decisions.append({"type": "reject", "message": reason})
            print(f"已经拒绝，理由: {reason}")
    print(f"所有操作的决策结果: {decisions}")
    # =====================================================================
    # 5. 恢复执行：将决策列表传给 Command(resume=...)
    # =====================================================================

    result = agent.invoke(
        Command(resume={"decisions": decisions}),
        config=config,
        version="v2"
    )
    print("恢复执行结果:", {result.value["messages"][-1].content})

else:
    print(f"未触发中断，resp:", {resp.value["messages"][-1].content})
    print(f"agent回复:{resp.value["messages"][-1].content}")
