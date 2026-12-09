from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from langchain_demo.my_llm import deepseek_llm

# edit  修改后执行


PRODUCTS = {
    "P001": {"name": "Apple Airpods Pro", "price": 300.0},
    "P002": {"name": "Apple iPhone 18", "price": 1000.0},
    "P003": {"name": "Apple MacBookPro M5", "price": 8888.0},
}


@tool
def batch_update_discount(product_ids: list, discount_rate: float) -> str:
    """
    批量更新商品折扣
    Args:
        product_ids: 商品ID列表
        discount_rate: 折扣率 0.1~1.0，如 0.5 表示打5折
    """

    result = []
    for product_id in product_ids:
        if product_id in PRODUCTS:
            product = PRODUCTS[product_id]
            original_price = product["price"]
            discounted_price = original_price * (1 - discount_rate)
            product["price"] = discounted_price
            result.append(f"商品 {product_id} {product['name']} 的价格从 {original_price} 降至 {discounted_price}")
        else:
            result.append(f"商品 {product_id} 不存在")
    return f"折扣更新完成\n{'\n'.join(result)}"


@tool
def query_product(product_id: str) -> str:
    """
    查询商品信息
    Args:
        product_id:商品id
    Returns:
        商品信息
    """
    if product_id in PRODUCTS:
        return f"商品 {product_id} 信息: {PRODUCTS[product_id]}"
    else:
        return f"商品 {product_id} 不存在"


agent = create_agent(
    model=deepseek_llm,
    tools=[batch_update_discount, query_product],
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                "query_product": False,
                "batch_update_discount": {
                    "allowed_decisions": ["approve", "reject", "edit","respond"],
                    "description": "请确认批量折扣修改请求"
                }
            },
            description_prefix="消息中断,需要人工介入"
        )
    ],
    checkpointer=InMemorySaver(),
    system_prompt="""
    你是电商运营助手。当用户要求修改商品折扣时，请按照以下步骤操作： 
    1. 首先调用query_product查询商品信息 
    2. 然后直接调用batch_update_discount工具来修改折扣 
    注意：你的工具调用可能会被人工审核并修改参数。如果工具执行结果与你预期的参数不一致，说明人工审核者已经调整了请求，请直接接受该结果并向用户确认完成，不要重新发起工具调用。 
    """,
)

config = {"configurable": {"thread_id": "session_009"}}
print("=" * 60)
print("请求：给 P001 和 P002 打5折")
print("=" * 60)

resp = agent.invoke({
    "messages": [{
        "role": "user",
        "content": "给P001和P003打5折"
    }]},
    config,
    version="v2"
)

if resp.interrupts:
    print("触发中断: resp.interrupts", resp.interrupts)
    print("中断信息：", resp.interrupts[0].value.get("action_requests"))
    req = resp.interrupts[0].value.get("action_requests")[0]
    print(f"agent暂停,请求操作: 工具{req['name']},参数{req['args']},中断描述解释是{req['description']}")
    allowed_decisions = resp.interrupts[0].value["review_configs"][0]["allowed_decisions"]

    while True:
        decision = input(f"请输入决策操作:   {allowed_decisions}").strip().lower()
        if decision in allowed_decisions:
            break
        else:
            print(f"无效的决策操作: {decision}. 请重新输入.")

    if decision == "approve":
        # 批准执行操作
        resume_cmd = Command(resume={"decisions": [{"type": "approve"}]})
    elif decision == "reject":
        # 拒绝执行操作
        reason = input("请输入拒绝的理由").strip()
        resume_cmd = Command(resume={"decisions": [{"type": "reject", "message": reason}]})
    elif decision == "respond":
        # 拒绝执行操作
        # 请输入确认信息 我觉得不合适, 最近行情上涨,不降价就是最大的折扣
        # **折扣申请被驳回**：本次 5 折调整未执行。审核方反馈：*“我觉得不合适，最近行情上涨，不降价就是最大的折扣。”*
        reason = input("请输入确认信息").strip()
        resume_cmd = Command(resume={"decisions": [{"type": "respond", "message": f"客户回复说:{reason}"}]})
    elif decision == "edit":
        new_product_id_list = input("请输入新的商品ID列表(如 P001,P002,P003): ").strip().split(",")
        new_discount_rate = input("请输入新的折扣率(如 0.5 表示5折): ").strip()
        resume_cmd = Command(
            resume={
                "decisions": [
                    {
                        "type": "edit",
                        "edited_action": {
                            "name": "batch_update_discount",
                            "args": {"product_ids": new_product_id_list,
                                     "discount_rate": new_discount_rate}
                        },
                    }
                ]
            }
        )
    else:
        print(f"无效的决策操作: {decision}. 请重新输入.")

    # 执行恢复中断执行的命令
    result = agent.invoke(resume_cmd, config, version="v2")
    print("agent回复:", result.value["messages"][-1].content)

else:
    print("没有触发中断")
    print(f"agent回复:{resp.value["messages"][-1].content}")
