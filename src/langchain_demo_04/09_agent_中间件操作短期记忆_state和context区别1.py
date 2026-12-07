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

from demo.out_resp import analyze_state
from langchain_demo.my_llm import deepseek_llm


# @after_model是langchainAgent执行流程中的后置拦截器
# 在模型生成响应后触发

# 输出校验:验证模型响应的合规性(如敏感词过滤)
# 消息预处理,进行裁剪/删除/总结历史消息,控制上下文长度,可以参考"超出LLM上下文解决方案"
# 状态管理 基于模型输出动态修改agent的短期记忆（AgentState）

# 1. 定义Agent格式化返回结构
class OrderQueryResult(BaseModel):
    """订单查询响应结构"""
    order_id: str  # 订单ID
    product_name: str  # 订单中商品名称
    price: float  # 订单金额
    status: str  # 订单状态


class InventoryQueryResult(BaseModel):
    """库存查询响应结构"""
    product_name: str  # 商品名称
    stock_quantity: int  # 库存数量


# 2. 模拟数据库数据
MOCK_DATABASE = {
    "orders": {
        "order_001": OrderQueryResult(order_id="order_001", product_name="华为手机", price=1999.00, status="已发货"),
        "order_002": OrderQueryResult(order_id="order_002", product_name="苹果电脑", price=2999.00, status="待发货"),
        "order_003": OrderQueryResult(order_id="order_003", product_name="三星显示器", price=3999.00, status="已签收"),
    },
    "inventory": {"华为手机": InventoryQueryResult(product_name="华为手机", stock_quantity=50),
                  "苹果电脑": InventoryQueryResult(product_name="苹果电脑", stock_quantity=20),
                  "三星显示器": InventoryQueryResult(product_name="三星显示器", stock_quantity=30),
                  }
}


# 自定义状态类
class OrderState(AgentState):
    """自定义状态"""
    product_name: str | None


@after_model
def mange_order_state(state: AgentState, runtime: Runtime) -> Dict[str, Any] | None:
    print("state: ", state)

    if "structured_response" not in state:
        return None

    # 获取AI大模型结构化输出结果
    structured_response = state["structured_response"]

    if structured_response is None:
        return None

    if isinstance(structured_response, OrderQueryResult):
        product_name = structured_response.product_name
        return {"product_name": product_name}

    elif isinstance(structured_response, str):
        product_name = json.loads(structured_response).get("product_name")
        return {"product_name": product_name}
    else:
        return None


@tool
def get_order_info(order_id: str, runtime: ToolRuntime) -> Command:
    """根据订单ID查询订单信息
    Args:
        order_id (str): 订单ID
        runtime (ToolRuntime):  工具运行时,可以访问和更新状态
    Returns:
        Command (Command): 包含订单详情和状态更新的命令对象
    """

    order_data = MOCK_DATABASE["orders"].get(order_id)
    if order_data:
        # 创建一个Command对象,包含订单数据和状态更新
        return Command(
            update={
                "product_name": order_data.product_name,
                "messages": [
                    ToolMessage(
                        content=f"订单ID: {order_data.order_id}, 商品名称: {order_data.product_name}, 价格: {order_data.price}, 状态: {order_data.status}",
                        tool_call_id=runtime.tool_call_id,
                    )
                ],
                # 换成JSON方式返回数据
                "structured_response": json.dumps(order_data.model_dump(), ensure_ascii=False, indent=4)
            }
        )
    else:
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=f"错误,未找到订单ID: {order_id}",
                        tool_call_id=runtime.tool_call_id,
                    )
                ]
            }
        )


@tool
def get_product_inventory(runtime: ToolRuntime) -> InventoryQueryResult:
    """查询商品库存
    """
    print("runtime: ", runtime)
    product_name = (runtime.state or {}).get("product_name")
    if not product_name:
        raise ValueError(f"请先查询订单,再查询商品库存")

    inventory_data = MOCK_DATABASE["inventory"].get(product_name)

    if inventory_data:
        return json.dumps(inventory_data.model_dump(), ensure_ascii=False, indent=4)
        # return inventory_data
    else:
        raise ValueError("商品不存在")



agent = create_agent(model=deepseek_llm,
                     tools=[get_order_info, get_product_inventory],
                     middleware=[mange_order_state],
                     response_format=ToolStrategy(Union[OrderQueryResult, InventoryQueryResult]),
                     state_schema=OrderState,
                     checkpointer=InMemorySaver(),
                     )

# 测试调用
config = {"configurable": {"thread_id": "session_011"}}

# 创建订单测试
resp = agent.invoke({
    "messages": [{"role": "user", "content": "查询订单order_001的信息"}],
}, config,
)

# 以上传递的state内容和context内容都可以在Agent中工具或者中间件中进行获取使用，那么两者有什么区别？
# state:state用于管理Agent的短期记忆，决定了一个会话线程（thread）中，Agent可以记住哪些自定义的业务数据，其值可以在单次会话的生命周期内，通过工具（Tools）或中间件（如 @before_model, @after_model）进行读取和更新。
# context:context用于定义传递Agent的静态或半静态的上下文信息，这些信息更像对话发生的“背景板”或“环境变量”，在会话开始时设定，在会话过程中通常保持不变。

print(resp["structured_response"])

resp = agent.invoke({
    "messages": [{"role": "user", "content": "这个订单中的商品库存有多少"}]
}, config,
)

print(resp["structured_response"])

resp = agent.invoke({
    "messages": [{"role": "user", "content": "查询订单order_002的信息"}]
}, config,
)

print(resp["structured_response"])

resp = agent.invoke({
    "messages": [{"role": "user", "content": "这个订单中的商品库存有多少"}]
}, config,
)

print(resp["structured_response"])

final_state = agent.get_state(config)
print("final_state", final_state)

print("最终produc_name的状态是 ", final_state.values["product_name"])

analyze_state(resp)
