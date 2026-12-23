# 对于涉及金融交易、数据删除、对外发送通知等高影响操作，最安全的做法莫过于让真人做最终确认。
# LangChain的HumanInTheLoopMiddleware提供了这一能力：Agent 在执行敏感工具前会自动暂停，等待人工审批后才能继续。

# 这个机制依赖LangGraph的Checkpointer（检查点）来实现状态持久化——Agent 在中断点保存当前状态，恢复时从同一检查点继续执行。


"""
案例:电商后台管理系统-高危操作人工审批
功能:对退款/改价等敏感操作设置人工审批流程
前置准备：
    1. 安装依赖: pip install langgraph-checkpoint-mysql pymysql
    2. 创建MySQL数据库: CREATE DATABASE langchain_guardrails_db;
"""
import json

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from langchain_demo.my_llm import deepseek_llm

ORDER_DATABASE = {
    "ORD001": {"user": "张三", "product": "iPhone 18 Pro MAX", "amount": 6999, "status": "已发货"},
    "ORD002": {"user": "李四", "product": "iPhone 17 Pro MAX", "amount": 5999, "status": "待发货"},
    "ORD003": {"user": "王五", "product": "iPhone 16 Pro MAX", "amount": 4999, "status": "已发货"},
    "ORD004": {"user": "赵六", "product": "iPhone 15 Pro MAX", "amount": 3999, "status": "待发货"},
}


@tool
def query_order(order_id: str) -> str:
    """
    查询订单基本信息
    Args:
        order_id: 如 ORD001

    Returns:

    """
    order = ORDER_DATABASE.get(order_id, "未找到该订单")
    if not order:
        return f"{order_id} 这个订单不存在"

    return f"订单{order_id}信息:{json.dumps(order, ensure_ascii=False)}"

# 当内置守卫无法满足特定业务需求时，LangChain 允许你通过自定义 Middleware 来编写自己的 Guardrails。
# 自定义 Middleware 可以挂载在 Agent 执行的之前或之后两个节点上，分别对应输入验证和输出校验。

@tool
def process_refund(order_id: str, order_status: str) -> str:
    """
    执行订单退款操作, 且更新订单状态
    Args:
        order_id: 订单Id  如 ORD001
        order_status: 新订单状态 如["已发货", "待发货", "已收货", "待收货", "已取消", "已退款"]

    Returns:

    """
    print(f"order_status 输出======>{order_status}")
    order = ORDER_DATABASE.get(order_id, "未找到该订单")
    if not order:
        return f"{order_id} 这个订单不存在"
    order["status"] = order_status
    return f"订单{order_id}信息:{json.dumps(order, ensure_ascii=False)}"


agent = create_agent(
    model=deepseek_llm,
    tools=[process_refund, query_order],
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                "process_refund": True,  # 退款需要人工审批
                "query_order": False,  # 查询自动放行
            }
        )
    ],
    checkpointer=InMemorySaver(),
    system_prompt="你是一个电商运营助手,可以回答用户问题",
)


def handle_interrupts(result, agent, config):
    """
    处理一轮或多轮中断,直到Agent不再触发中断为止
    返回: 最终的GraphOutput(此时reslut.interrupts为空)
    Args:
        result:
        agent:
        config:

    Returns:

    """
    while result.interrupts:
        interrupt_data = result.interrupts[0].value
        action_requests = interrupt_data["action_requests"]
        review_configs = interrupt_data["review_configs"]
        # 展示所有待人工介入操作
        print(f"\n ============================================================================")
        print(f"\n Agent中断 {len(action_requests)} 个操作需要人工介入处理")
        print(f"\n ============================================================================")

        for i, req in enumerate(action_requests):
            cfg = review_configs[i]
            print(f"\n  [{i}] 工具名称: {req['name']}")
            print(f"\n  [{i}] 参数: {req['args']}")
            print(f"\n  [{i}] 允许决策: {cfg['allowed_decisions']}")
        decisions = []
        print(f"\n{'·' * 40}")
        print(f"请按照顺序对以上操作作出决策")
        print(f"\n{'·' * 40}")

        for i, req in enumerate(action_requests):
            allowed = review_configs[i]["allowed_decisions"]
            print(f"\n 操作[{i}] {req['name']}")
            if req.get("args"):
                for k, v in req["args"].items():
                    print(f"\n  [{i}] 参数 {k}: {v}")

            hint_map = {
                "approve": "批准,按照原参数执行工具",
                "reject": "拒绝执行,附带拒绝理由说明",
                "edit": "修改参数后执行工具",
                "respond": "跳过工具执行,直接返回人工回复"

            }
            print(f"\n 可选操作 : ")
            for a in allowed:
                print(f" > {a} — {hint_map.get(a)}")

            # 等待有效输入
            while True:
                decision = input(f"  >>> 输入操作({'/'.join(allowed)}):").strip().lower()
                if decision in allowed:
                    break
                print(f" 无效输入，请重新输入, 当前操作只允许输入 :{allowed}")

            if decision == "approve":
                decisions.append({"type": "approve"})
                print(f" 批准,工具按照原参数执行")
            elif decision == "edit":
                print(f"  请输入修改后的参数 (直接回车保留原值) :")
                new_args = {}
                for k, v in req["args"].items():
                    new_v = input(f"  [{k}]>>> 原值;{str(v)}, 新值: ").strip().lower()
                    if new_v == "":
                        new_args[k] = v
                    else:
                        new_args[k] = new_v
                decisions.append(
                    {
                        "type": "edit",
                        "edited_action": {"name": req["name"], "args": new_args},
                    }
                )
                print(f" 修改后的参数: {new_args}")
            elif decision == "reject":
                reason = input(f"  请输入拒绝原因:").strip()
                if not reason:
                    reason = "用户未提供拒绝原因, 且当前操作被人工拒绝"
                decisions.append({"type": "reject", "message": reason})
                print(f"  已拒绝, 原因: {reason}")
            elif decision == "respond":
                reply = input(f" 请输入回复内容:").strip()
                if not reply:
                    reply = "已确认,没有补充信息"
                decisions.append({"type": "respond", "message": reply})
                print(f"  已跳过, 直接返回人工回复:{reply}")

        print(f"\n 人工处理提交,决策列表==>, {decisions}")
        result = agent.invoke(
            Command(resume={"decisions": decisions}),
            config=config,
            version="v2",
        )
    return result


# ========== 4. 运行流程 ==========
# 会话线程ID
config = {"configurable": {"thread_id": "sesion_011"}}

while True:
    print("\n ============================================================================")
    user_input = input("\n 用户请输入:").strip()
    if not user_input:
        continue
    lower_input = user_input.lower()

    if lower_input in ("exit", "q", "quit"):
        print(f"****退出程序****")
        break
    print("\n Agent思考中....   201 line")

    result = agent.invoke(
        {"messages": [{"role": "user", "content": user_input}]},
        config=config,
        version="v2"
    )

    result = handle_interrupts(result, agent, config)
    final_message = result.value["messages"][-1]
    print(f"\n 211 line Agent回复 {final_message.content}")
