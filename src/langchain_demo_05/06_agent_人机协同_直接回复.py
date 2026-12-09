"""
案例：respond 决策 —— 直接返回人工回复内容
Agent会与用户进行一次/多次信息确认，这个过程调用ask_customer工具，代码中调用该工具时进行人工介入，
要求用户只能“respond”进行信息确认，从而达到人工直接回复模型信息的效果。
由于可能存在多次信息确认所以代码中使用“while result.interrupts”。

代码运行中，如果提示没有 respond这种决策类型从而报错，要升级langchain，执行命令：pip install --upgrade langchain
respond与reject的区别在于：reject 会告诉模型"操作被拒绝"，模型需要另寻他法；而 respond 会返回一个成功的 ToolMessage，模型会认为工具调用成功并拿到了结果。这在设计"询问用户"类的工具时非常有用——工具本身并不做任何操作，它的"返回值"就是人工的回答。
Agent中LLM本身就具备反问用户，让用户输入内容确认的能力，那为什么还需要respond决策类型？实际上respond适合结构化工作流中固定的"需要外部输入"节点，而非让Agent自由发挥反问的场景（例如退款审批流程中确认退款金额，如让Agent自由发挥反问，可能根本不会反问确认而直接执行）。此外，Agent本身反问是“对话层面”的：Agent 输出一段文本→等待新用户消息→重新推理。respond 是把人工输入作为工具执行链中的一个环节注入，人工回复会以 ToolMessage 的形式返回给 Agent，Agent在同一条推理链上继续，而不是跳出工具执行流程重新开始一轮对话。
"""

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from langchain_demo.my_llm import deepseek_llm


# ===== 1. 定义工具 =====

@tool
def ask_customer(question: str) -> str:
    """
    向客户询问确认信息（占位工具——由人工回复来实现）
    注意：这个工具本身不做任何事，它的"返回值"就是人工的回复
    """
    # 正常流程下这个函数体不会被执行——respond 决策会跳过工具执行
    # 但如果有人错误地配置为 approve，这个函数会被调用
    raise RuntimeError("ask_customer 必须由人工回复，不允许直接执行！")


@tool
def query_order(order_id: str) -> str:
    """查询订单信息"""
    return f"订单 {order_id}：已付款，待发货，金额 ¥299.00"


@tool
def update_shipping_address(order_id: str, address: str) -> str:
    """更新收货地址"""
    return f"订单 {order_id} 的收货地址已更新为：{address}"


# ===== 2. 创建智能体 =====
agent = create_agent(
    model=deepseek_llm,
    tools=[query_order, ask_customer, update_shipping_address],
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                "ask_customer": {
                    "allowed_decisions": ["respond"],
                    "description": "人工介入：请回复确认的信息",
                },
                "query_order": False,
                "update_shipping_address": False,
            },
            description_prefix="消息中断，需要人工介入",
        ),
    ],
    checkpointer=InMemorySaver(),
    system_prompt=(
        "你是电商客服助手。如果需要向客户确认信息，请使用 ask_customer 工具。"
        "收到客户回复后，再执行后续操作（如修改地址、处理退款等）。"
    ),
)

# ===== 3. 运行并获取中断信息并进行处理  =====

config = {"configurable": {"thread_id": "session_01"}}
print("=" * 60)
print("请求：客户要修改收货地址，先确认新地址")
print("=" * 60)

result = agent.invoke(
    {"messages": [{
        "role": "user",
        "content": "订单 ORD-001 的客户想修改收货地址，帮我跟客户确认一下新地址"
    }]},
    config=config,
    version="v2",
)

# 使用 while 循环处理可能出现的多次中断
while result.interrupts:
    print("触发中断，result:", result)

    # 1.输出中断信息
    req = result.interrupts[0].value["action_requests"][0]
    print(f"\n Agent 暂停！申请的操作：")
    print(f"   -待调用工具：{req['name']}")
    print(f"   -参数：{req['args']}")
    print(f"   -中断描述：{req['description']}")

    # 2. 获取当前工具允许的决策类型
    allowed_decisions = result.interrupts[0].value["review_configs"][0]['allowed_decisions']
    print(f"   允许的决策类型：{allowed_decisions}")

    # 3. 等待用户输入决策内容，只能输入允许的决策类型中的一个
    while True:
        decision = input(f"\n请输入决策类型 (选择其中一个：{allowed_decisions}): ").strip().lower()
        if decision in allowed_decisions:
            break
        print(f"无效输入，请输入 {allowed_decisions} 中的一个，当前输入：{decision}")

    # 4.根据用户输入的决策类型，生成恢复执行的命令
    if decision == "approve":
        # 批准执行操作
        resume_cmd = Command(resume={"decisions": [{"type": "approve"}]})
    elif decision == "reject":
        # 拒绝操作
        reason = input("请输入拒绝原因: ").strip()
        if not reason:
            reason = "用户拒绝了该操作"
        resume_cmd = Command(
            resume={"decisions": [{"type": "reject", "message": f"用户拒绝了该操作，原因：{reason}"}]}
        )
    elif decision == "respond":
        # 直接回复确认信息
        confirm = input("请输入确认信息: ").strip()
        resume_cmd = Command(
            resume={"decisions": [{"type": "respond", "message": f"客户说：{confirm}"}]}
        )
    else:
        print("未知决策类型，无法处理。")

    # 5. 执行恢复执行的命令
    result = agent.invoke(resume_cmd, config=config, version="v2")
    print("恢复执行后最终 result:", result)

print(f"[Agent回复]: {result.value['messages'][-1].content}")
