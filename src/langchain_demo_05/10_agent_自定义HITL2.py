from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import after_model
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import Runtime
from langgraph.types import interrupt, Command

from langchain_demo.my_llm import deepseek_llm

ORDERS = {
    "ORDER001": {"user": "张三", "amount": 200, "status": "已付款"},
    "ORDER002": {"user": "李四", "amount": 3200, "status": "已付款"},
    "ORDER003": {"user": "王五", "amount": 15200, "status": "已发货"},
}


"""
可以更新模拟订单数据的状态
"""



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
def process_refund(order_id: str, order_status:str) -> str:
    """
    执行退款操作
    Args:
        order_id: 订单编号 如 ORDER001
        order_status: 订单状态 如 ["已退款", "已取消", "已付款", "已交易"]

    Returns:
        退款成功消息
    """
    order = ORDERS.get(order_id)
    if not order:
        return f"订单不存在"
    else:
        ORDERS[order_id]["status"] = order_status
        return f"已为用户{order['user']}订单{order_id}执行退款操作, 退款金额是{order['amount']}"


# ===== 3. 自定义 HITL 中间件：按金额阈值动态人工介入审批 =====
# 使用 @after_model 中间件，在 LLM 生成工具调用之后、工具实际执行之前运行，
# 检查模型是否调用了 process_refund 工具，若退款金额 > 500 则触发人工审批。
@after_model
def human_in_the_loop(state: AgentState, runtime: Runtime) -> dict | None:
    """
    人工介入审批中间件.
    逻辑:
    1.检查模型是否调用了 process_refund 工具
    2.若退款金额<=500, 则返回None 自动放行
    3.若退款金额>500,则调用interrupt()暂停,等待人工介入确认
        - approve:返回None,工具正常执行
        - reject:返回含拒绝消息的ToolMessage, 工具不执行

    """
    # print("state: ",state)
    # 取出消息列表里的最后一条；没有消息或列表为空时取 None
    last_message = state["messages"][-1] if state.get("messages") else None

    # 没有消息，或者它不是带 tool_calls 的消息（如用户消息/工具结果），
    # 说明轮不到我管，直接放行（返回 None = 不修改状态）
    if not last_message or not hasattr(last_message, "tool_calls"):
        return None

    for tool_call in last_message.tool_calls:
        if tool_call["name"] != "process_refund":
            continue  # 只关心退款操作
        order_id = tool_call.get("args", {}).get("order_id", "")
        order = ORDERS.get(order_id)

        if order["amount"] <= 500:
            print(f"\n [自定义HITL]订单 {order_id} 金额 {order['amount']} <= 500, 不触发人工审批")
            return None

        print(f"\n [自定义HITL]订单 {order_id} 金额 {order['amount']} > 500, 触发人工审批")

        review_result = interrupt(
            {
                "action_requests": [{
                    "name": tool_call["name"],
                    "args": tool_call["args"],
                    "description": (f"退款审批:订单{order_id}, 用户{order['user']}, 订单金额{order['amount']}"),
                }],
                "review_configs": [{
                    "action_name": tool_call["name"],
                    "allowed_decisions": ["approve", "reject"],
                }],
            }
        )

        print("review_result: ", review_result)
        decision = review_result["decisions"][0]

        if decision["type"] == "approve":
            print(f"\n [自定义HITL]人工审批通过工具正常执行, 继续执行退款")
            return None
        elif decision["type"] == "reject":
            # reason_input = input("请输入拒绝理由: ")
            reason = decision.get("message", "退款申请被拒绝")
            print(f" >>> 已拒绝 {reason}")
            return {
                "messages": [ToolMessage(
                    content=reason,
                    tool_call_id=tool_call["id"]
                )]
            }

    return None


agent = create_agent(
    # model=deepseek_pro_llm,
    model=deepseek_llm,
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

    if user_input in ("exit", "q", "quit"):
        print("退出程序")
        break

    next_input = {"messages": [{"role": "user", "content": user_input}]}

    while True:
        print(f"agent回复中.....", end="", flush=True)
        interrupted = False

        for chunk in agent.stream(next_input,
                                  config=config,
                                  stream_mode=["updates", "messages"],
                                  version="v2",
                                  ):
            # print("=========" * 50)
            # print(f"chunk: {chunk}")
            # print("========="*50)
            if chunk["type"] == "messages":
                token_data = chunk["data"]
                token_chunk = token_data[0]
                if token_chunk.content:
                    print(token_chunk.content, end="", flush=True)

            elif chunk["type"] == "updates":
                update_data = chunk["data"]
                if "__interrupt__" in update_data:
                    interrupted = True
                    print(f" Agent触发中断, 等待人工确认 ====================================================")
                    interrupt_raw = update_data["__interrupt__"]
                    action_requests = interrupt_raw[0].value["action_requests"]
                    review_configs = interrupt_raw[0].value["review_configs"]

                    print(f"\n 本次中断包含{len(action_requests)}个审批请求, 详细信息如下:")
                    for i, req in enumerate(action_requests):
                        cfg = review_configs[i]
                        print(f"  [{i}]  {req['name']} | 参数: {req['args']} | 允许的操作: {cfg['allowed_decisions']}")

                    # 逐个收集决策(多工具同时中断时,顺序变序一致)
                    decisions = []
                    for i, req in enumerate(action_requests):
                        cfg = review_configs[i]
                        allowed = cfg["allowed_decisions"]
                        print(f"\n 操作[{i}]: 工具:{req['name']} ================")
                        print("req 里边有什么??? ===> ", req)
                        for k, v in req.get("arguments", {}).items():
                            print(f"   参数 {k}, 参数 {v}")
                        print(f"  允许的操作: {allowed}")

                        while True:
                            decision = input(f"  请输入决策: ({'/'.join(allowed)}) :  ").strip().lower()
                            if decision in allowed:
                                break
                            print(f"允许  {allowed}")

                        if decision == "approve":
                            decisions.append({"type": "approve"})
                            print(f"已经批准, 按照原参数执行")
                        elif decision == "reject":
                            reason = input(f"请输入拒绝理由: ").strip() or "操作被拒绝"
                            decisions.append({"type": "reject", "message": reason})
                            print(f"操作被拒绝, 理由是: {reason}")

                    next_input = Command(resume={"decisions": decisions})
                    break

        if not interrupted:
            print()
            break
        else:
            print("\n Agent正在恢复执行...")
