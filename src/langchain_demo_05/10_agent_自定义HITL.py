from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import after_model
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import Runtime
from langgraph.types import interrupt

from langchain_demo.my_llm import deepseek_pro_llm

ORDERS = {
    "ORDER001": {"user": "张三", "amount": 200, "status": "已付款"},
    "ORDER002": {"user": "李四", "amount": 3200, "status": "已付款"},
    "ORDER003": {"user": "王五", "amount": 15200, "status": "已发货"},
}


@tool
def query_order(order_id: str) -> str:
    """
    查询订单信息
    Args:
        order_id:订单编号 如 ORDER001

    Returns:
        订单信息

    """
    order = ORDERS.get(order_id)
    if not order:
        return f"订单不存在"
    else:
        return (f"订单{order_id} : 用户{order['user']},"
                f"金额{order['amount']}, 状态{order['status']}")


@tool
def process_refund(order_id: str) -> str:
    """
    执行退款操作
    Args:
        order_id: 订单编号 如 ORDER001

    Returns:
        退款成功消息
    """
    order = ORDERS.get(order_id)
    if not order:
        return f"订单不存在"
    else:
        return f"已为用户{order['user']}订单{order_id}执行退款操作, 退款金额是{order['amount']}"


# ===== 3. 自定义 HITL 中间件：按金额阈值动态人工介入审批 =====
# 使用 @after_model 中间件，在 LLM 生成工具调用之后、工具实际执行之前运行，
# 检查模型是否调用了 process_refund 工具，若退款金额 > 500 则触发人工审批。
@after_model
def human_in_the_loop(state: AgentState, runtime: Runtime) -> dict | None:
    """
    人工介入审批中间件.
    逻辑:
    1. 检查模型是否调用了 process_refund 工具
    2. 如果调用了 process_refund 工具，则检查退款金额是否 > 500
    3. 如果退款金额 > 500，则触发人工审批, 否则不触发,返回None
        approve:返回None,工具正常执行
        reject:返回含拒绝消息的ToolMessage, 工具不执行

    """
    print("state: ",state)
    last_message = state["messages"][-1] if state.get("messages") else None
    if not last_message or not hasattr(last_message, "tool_call"):
        return None

    # todo 需要分析语法含义
    for tool_call in last_message.tool_calls:
        if tool_call["name"] != "process_refund":
            continue #只关心退款操作
        order_id = tool_call.get("args,",{}).get("order_id","")
        order = ORDERS.get(order_id)

        if order["amount"]<=500:
            print(f"\n [自定义HITL]订单 {order_id} 金额 {order['amount']} <= 500, 不触发人工审批")
            return None

        print(f"\n [自定义HITL]订单 {order_id} 金额 {order['amount']} > 500, 触发人工审批")

        review_result = interrupt(
            {
                "action_request":[{
                    "name": tool_call["name"],
                    "args": tool_call["args"],
                    "description":(f"退款审批:订单{order_id}, 用户{order['user']}, 订单金额{order['amount']}"),
                }],
                "review_configs":[{
                    "action_name": tool_call["name"],
                    "allowed_decisions": ["approve", "reject"],
                }],
            }
        )

        print("review_result: ", review_result)
        decision=review_result["decisions"][0]

        if decision["type"] in ("approve","yes","y"):
            print(f"\n [自定义HITL]人工审批结果: {decision['decision']}, 工具正常执行")
            return None
        elif decision["type"] in ("reject", "no", "n"):
            # reason_input = input("请输入拒绝理由: ")
            reason = decision.get("message","退款申请被拒绝")
            print(f" >>> 已拒绝 {reason}")
            return {
                "messages":[ToolMessage(
                    content=reason,
                    tool_call_id=tool_call["id"]
                )]
            }

    return None


agent = create_agent(
    model=deepseek_pro_llm,
    tools=[query_order, process_refund],
    middleware=[human_in_the_loop],
    checkpointer=InMemorySaver(),
    system_prompt="你是电商助手,可以回答用户关于订单的问题",
)

config = {"configurable": {"thread_id": "session_012"}}

while True:
    user_input = input("用户: ").strip()

    if not user_input:
        continue

    if user_input in ("exit","q","quit"):
        print("退出程序")
        break

    next_input = {"messages":[{"role":"user","content":user_input}]}

    while True:
        print(f"agent回复中.....",end="",flush=True)
        interrupted = False






























