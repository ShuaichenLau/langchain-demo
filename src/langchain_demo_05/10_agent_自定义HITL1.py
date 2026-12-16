"""
案例：自定义 HITL 逻辑 —— 按金额阈值动态人工介入
功能：退款金额 > 500 才触发人工介入确认；≤ 500 自动放行。
"""

from langchain.agents import create_agent
from langchain.agents.middleware import after_model, AgentState
from langchain.tools import tool
from langchain_core.messages import ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import Runtime
from langgraph.types import interrupt, Command

from langchain_demo.my_llm import deepseek_llm

# ===== 1. 模拟订单数据库 =====

ORDERS = {
    "ORD001": {"user": "张三", "amount": 200, "status": "已付款"},
    "ORD002": {"user": "李四", "amount": 3000, "status": "已付款"},
    "ORD003": {"user": "王五", "amount": 15000, "status": "已发货"},
}


# ===== 2. 定义工具 =====

@tool
def query_order(order_id: str) -> str:
    """
    查询订单信息
    Args：
      order_id: 订单编号，如 ORD002
    Returns：
      订单信息
    """
    order = ORDERS.get(order_id)
    if not order:
        return f"订单 {order_id} 不存在"
    return (f"订单 {order_id}：用户 {order['user']}，"
            f"金额 ¥{order['amount']}，状态 {order['status']}")


@tool
def process_refund(order_id: str) -> str:
    """
    执行退款操作
    Args：
      order_id: 订单编号，如 ORD002
    Returns：
      退款成功消息
    """
    order = ORDERS.get(order_id)
    if not order:
        return f"订单 {order_id} 不存在，无法退款"
    return (f"订单 {order_id}（{order['user']}）已退款，退款金额{order['amount']}")


# ===== 3. 自定义 HITL 中间件：按金额阈值动态人工介入审批 =====
# 使用 @after_model 中间件，在 LLM 生成工具调用之后、工具实际执行之前运行，
# 检查模型是否调用了 process_refund 工具，若退款金额 > 500 则触发人工审批。

@after_model
def human_in_the_loop(state: AgentState, runtime: Runtime) -> dict | None:
    """
    人工介入审批中间件。

    逻辑：
      - 检查模型是否调用了 process_refund
      - 若退款金额 ≤ 500，则返回 None，自动放行
      - 若退款金额 > 500，则调用 interrupt() 暂停，等待人工介入确认
        · approve：返回 None，工具正常执行
        · reject：返回含拒绝消息的 ToolMessage，工具不执行
    """
    # print("state:", state)
    last_message = state["messages"][-1] if state.get("messages") else None
    if not last_message or not hasattr(last_message, "tool_calls"):
        return None  # 没有工具调用，放行

    for tool_call in last_message.tool_calls:
        if tool_call["name"] != "process_refund":
            continue  # 只关心退款操作

        order_id = tool_call.get("args", {}).get("order_id", "")
        order = ORDERS.get(order_id)

        # 如果订单金额 ≤ 500，则自动放行
        if order["amount"] <= 500:
            print(f"\n[自定义HITL] 订单 {order_id} 金额 {order['amount']} ≤ 500，自动放行")
            return None

        # 如果订单金额 > 500，则触发中断，等待人工介入确认
        print(f"\n[自定义HITL] 订单 {order_id} 金额 {order['amount']} > 500，触发人工审批！")

        # interrupt() 是 LangGraph 原语，在这里调用会暂停整个图的执行
        review_result = interrupt({
            "action_requests": [{
                "name": tool_call["name"],
                "args": tool_call["args"],
                "description": (f"退款审批：订单 {order_id}，用户 {order['user']}，订单金额 {order['amount']}"),
            }],
            "review_configs": [{
                "action_name": tool_call["name"],
                "allowed_decisions": ["approve", "reject"],
            }],
        })

        # 处理审批结果，根据用户输入的决策来继续执行退款或拒绝退款
        # 当用户输入 approve/reject时，review_result中会包含一个决策对象
        print("review_result:", review_result)
        decision = review_result["decisions"][0]

        if decision["type"] == "approve":
            print(f"   >>> 审批通过，继续执行退款")
            return None  # 放行，工具正常执行

        elif decision["type"] == "reject":
            reason = decision.get("message", "退款申请被拒绝")
            print(f"   >>> 已拒绝：{reason}")
            # 不放行，返回一条合成 ToolMessage，
            # 模型会看到"工具被拒绝了"，不会继续执行退款
            return {
                "messages": [ToolMessage(
                    content=reason,
                    tool_call_id=tool_call["id"],
                )]
            }

    return None  # 没有需要审批的操作，放行


# ===== 4. 创建智能体（传入自定义 人工介入处理 中间件）=====

agent = create_agent(
    model=deepseek_llm,
    tools=[query_order, process_refund],
    middleware=[human_in_the_loop],  # 自定义中间件替代 HumanInTheLoopMiddleware
    checkpointer=InMemorySaver(),
    system_prompt=(
        "你是电商助手，可以回答用户关于订单的问题。"
    ),
)

config = {"configurable": {"thread_id": "session_01"}}

# ===== 5. 对话测试 =====

while True:
    user_input = input("\n你: ").strip()

    if user_input.lower() in ("exit", "quit", "q"):
        print("再见！")
        break

    if not user_input:
        continue

    # 本次对话的输入，首次是普通消息，中断后会被替换为 Command(resume=(decisions))
    next_input = {"messages": [{"role": "user", "content": user_input}]}

    # 内层循环：处理同一轮对话中的多次中断
    while True:
        print("[Agent 回复]: ", end="", flush=True)

        interrupted = False  # 本轮 stream 是否因中断而跳出

        for chunk in agent.stream(
                next_input,
                config=config,
                stream_mode=["updates", "messages"],
                version="v2",
        ):
            if chunk["type"] == "messages":
                token_data = chunk["data"]
                # token_data 是 (token_chunk, metadata) 元组
                token_chunk = token_data[0]
                if token_chunk.content:
                    print(token_chunk.content, end="", flush=True)

            elif chunk["type"] == "updates":
                update_data = chunk["data"]
                if "__interrupt__" in update_data:
                    interrupted = True

                    print("=" * 60)
                    print("Agent中断已触发！Agent 等待人工确认…")
                    print("=" * 60)

                    # 提取中断详情
                    interrupt_raw = update_data["__interrupt__"]
                    action_requests = interrupt_raw[0].value["action_requests"]
                    review_configs = interrupt_raw[0].value["review_configs"]

                    print(f"\n  本次中断包含 {len(action_requests)} 个待审批操作：")
                    for i, req in enumerate(action_requests):
                        cfg = review_configs[i]
                        print(f"    [{i}] {req['name']}  |  参数: {req['args']}  |  允许: {cfg['allowed_decisions']}")

                    # 按顺序逐个收集决策（多工具同时中断时，顺序必须一致）
                    decisions = []
                    for i, req in enumerate(action_requests):
                        cfg = review_configs[i]
                        allowed = cfg["allowed_decisions"]

                        print(f"\n  ———— 操作 [{i}]：工具：{req['name']} ————")
                        # for k, v in req.get("arguments", {}).items():
                        for k, v in req.get("args", {}).items():
                            print("req 里边有什么??? ===> ", req)
                            print(f"     参数：{k}: {v}")
                        print(f"   允许: {allowed}")

                        while True:
                            decision = input(f"   >>> 请输入 ({'/'.join(allowed)}): ").strip().lower()
                            if decision in allowed:
                                break
                            print(f"   只允许: {allowed}")

                        if decision == "approve":
                            decisions.append({"type": "approve"})
                            print(f"   已批准: 按原参数执行")
                        elif decision == "reject":
                            reason = input(f"   拒绝原因: ").strip() or "操作被拒绝"
                            decisions.append({"type": "reject", "message": reason})
                            print(f"   已拒绝：{reason}")

                    # 构造恢复命令，替换下一轮 stream 的输入
                    next_input = Command(resume={"decisions": decisions})
                    break  # 跳出 for，回到内层 while 顶部

        # ── 判断去向 ──
        if not interrupted:
            # for 循环正常结束 → 本轮对话完成，跳出内层 while，回到外层等下一句
            print()  # 末尾换行
            break  # 跳出内层 while，回到外层等下一个用户输入
        else:
            # for 循环被 break（有中断）→ 内层 while 回到顶部，用 next_input 恢复执行
            # 打印一个空行作为中断→恢复执行分割标志
            print("\nAgent正在恢复执行…\n")
            # 继续内层循环，用 Command(resume=...) 调用 agent.stream
