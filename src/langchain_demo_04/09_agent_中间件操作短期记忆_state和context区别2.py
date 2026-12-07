import json
from typing import Any, Dict, Union

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import after_model
from langchain.agents.structured_output import ToolStrategy
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import ToolRuntime
from langgraph.runtime import Runtime
from langgraph.types import Command
from pydantic import BaseModel

from langchain_demo.my_llm import deepseek_llm


class OrderQueryResult(BaseModel):
    """订单查询响应结构"""
    order_id: str
    product_name: str
    price: float
    status: str


class InventoryQueryResult(BaseModel):
    """库存查询响应结构"""
    product_name: str
    stock_quantity: int


MOCK_DATABASE = {
    "orders": {
        "order_001": OrderQueryResult(order_id="order_001", product_name="华为手机", price=1999.00, status="已发货"),
        "order_002": OrderQueryResult(order_id="order_002", product_name="苹果电脑", price=2999.00, status="待发货"),
    },
    "inventory": {
        "华为手机": InventoryQueryResult(product_name="华为手机", stock_quantity=50),
        "苹果电脑": InventoryQueryResult(product_name="苹果电脑", stock_quantity=20),
    },
}


class OrderState(AgentState):
    """自定义状态"""
    product_name: str | None


@tool
def get_order_info(order_id: str, runtime: ToolRuntime) -> Command:
    """根据订单ID查询订单信息。

    Args:
        order_id: 订单ID
    """
    order_data = MOCK_DATABASE["orders"].get(order_id)
    if not order_data:
        return Command(update={"messages": [ToolMessage(
            content=f"错误，未找到订单ID {order_id}",
            tool_call_id=runtime.tool_call_id,
        )]})

    return Command(update={
        "product_name": order_data.product_name,              # ⭐ 只写业务字段
        "messages": [ToolMessage(
            content=(f"订单ID: {order_data.order_id}，"
                     f"商品名称: {order_data.product_name}，"
                     f"价格: {order_data.price}，"
                     f"状态: {order_data.status}"),
            tool_call_id=runtime.tool_call_id,
        )],
        # ❌ 不写 structured_response，交给 ToolStrategy
    })


@tool
def get_product_inventory(runtime: ToolRuntime) -> str:
    """查询商品库存（使用当前订单关联的商品）"""
    product_name = (runtime.state or {}).get("product_name")
    if not product_name:
        raise ValueError("请先查询订单，再查询商品库存")

    inv = MOCK_DATABASE["inventory"].get(product_name)
    if not inv:
        raise ValueError(f"未找到商品「{product_name}」的库存")

    return json.dumps(inv.model_dump(), ensure_ascii=False)


@after_model
def manage_order_state(state: AgentState, runtime: Runtime) -> Dict[str, Any] | None:
    """基于 structured_response 同步 product_name 到 state"""
    sr = state.get("structured_response")
    if sr is None:
        return None

    # ⭐ 兼容三种形态：Pydantic 对象 / dict / JSON 字符串
    if isinstance(sr, OrderQueryResult):
        return {"product_name": sr.product_name}
    if isinstance(sr, dict):
        return {"product_name": sr.get("product_name")} if sr.get("product_name") else None
    if isinstance(sr, str):
        try:
            data = json.loads(sr)
            return {"product_name": data.get("product_name")} if data.get("product_name") else None
        except (json.JSONDecodeError, ValueError):
            return None
    return None


agent = create_agent(
    model=deepseek_llm,
    tools=[get_order_info, get_product_inventory],
    middleware=[manage_order_state],
    response_format=ToolStrategy(Union[OrderQueryResult, InventoryQueryResult]),
    state_schema=OrderState,
    checkpointer=InMemorySaver(),
)

config = {"configurable": {"thread_id": "session_011"}}

# 4 轮测试
for q in ["查询订单order_001的信息",
          "这个订单中的商品库存有多少",
          "查询订单order_002的信息",
          "这个订单中的商品库存有多少"]:
    resp = agent.invoke({"messages": [{"role": "user", "content": q}]}, config)
    sr = resp.get("structured_response")
    print(f"Q: {q}")
    print(f"  structured_response: {sr!r}")
    print(f"  product_name: {resp.get('product_name')}")

final = agent.get_state(config)
print(f"\n最终 product_name = {final.values.get('product_name')!r}")