"""
案例：商品打折工具调用时人工介入修改参数
"""

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from langchain_demo.my_llm import deepseek_llm

# ===== 1. 模拟商品数据库 =====

PRODUCTS = {
    "P001": {"name": "AirPods Pro", "price": 1000},
    "P002": {"name": "iPhone 15", "price": 2000},
    "P003": {"name": "MacBook Air", "price": 3000},
}


# ===== 2. 定义工具 =====
@tool
def batch_update_discount(product_ids: list, discount_rate: float) -> str:
    """
    批量更新商品折扣
    Args:
        product_ids: 商品ID列表，如 ["P001", "P002"]
        discount_rate: 折扣率，0.1~1.0，如 0.5 表示打5折
    """
    results = []
    for pid in product_ids:
        if pid in PRODUCTS:
            product_name = PRODUCTS[pid]['name']
            price = PRODUCTS[pid]["price"]
            new_price = price * discount_rate
            results.append(f"{product_name}: 原价¥{price} → ¥{new_price}")
    return "折扣更新完成：\n" + "\n".join(results)


@tool
def query_product(product_id: str) -> str:
    """查询商品信息"""
    p = PRODUCTS.get(product_id)
    product_name = p['name']
    price = p['price']
    return f"{product_name} 当前售价 ¥{price}" if p else "未找到"


# ===== 3. 创建智能体 =====
agent = create_agent(
    model=deepseek_llm,
    tools=[query_product, batch_update_discount],
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                "query_product": False,
                "batch_update_discount": {
                    "allowed_decisions": ["approve", "edit", "reject"],
                    "description": "请确认批量折扣修改请求",
                },

            },
            description_prefix="消息中断，需要人工介入",
        ),
    ],
    checkpointer=InMemorySaver(),
    system_prompt="""你是电商运营助手。当用户要求修改商品折扣时，请按照以下步骤操作：
                    1. 首先调用query_product查询商品信息
                    2. 然后直接调用batch_update_discount工具来修改折扣
                    注意：你的工具调用可能会被人工审核并修改参数。如果工具执行结果与你预期的参数不一致，说明人工审核者已经调整了请求，请直接接受该结果并向用户确认完成，不要重新发起工具调用。
                    """,
)

# ===== 4. 运行并获取中断信息并进行处理  =====

config = {"configurable": {"thread_id": "session_01"}}
print("=" * 60)
print("请求：给 P001 和 P002 打5折")
print("=" * 60)

result = agent.invoke(
    {"messages": [{
        "role": "user",
        "content": "给 P001 和 P002 打5折"
    }]},
    config=config,
    version="v2",
)


if result.interrupts:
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
    elif decision == "edit":
        # 修改操作
        new_product_id_list = input("请输入新的商品ID列表（如 P001,P002,P003）: ").strip().split(',')
        new_discount_rate = float(input("请输入新的折扣率（0.1~1.0）: ").strip())

        resume_cmd = Command(
            resume={"decisions": [
                {
                    "type": "edit",
                    "edited_action": {
                        "name": "batch_update_discount",
                        "args": {
                            "product_ids": new_product_id_list,
                            "discount_rate": new_discount_rate
                        }
                    },
                }
            ]}
        )
    else:
        print("未知决策类型，无法处理。")

    # 5. 执行恢复执行的命令
    result = agent.invoke(resume_cmd, config=config, version="v2")
    print("恢复执行后最终 result:", result)
    print(f"\n [Agent回复]：{result.value['messages'][-1].content}")

else:
    print("未触发中断，result:", result)
    print(f"[Agent回复]: {result.value['messages'][-1].content}")
