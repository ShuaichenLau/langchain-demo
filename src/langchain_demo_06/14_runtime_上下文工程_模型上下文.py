from dataclasses import dataclass

from langchain.agents import create_agent
from langchain.agents.middleware import dynamic_prompt, ModelRequest
from langchain_core.tools import tool
from langgraph.store.memory import InMemoryStore

from langchain_demo.my_llm import deepseek_llm


@dataclass
class Context:
    user_id: str
    user_role: str  # admin管理员 | customer客户
    deployment_env: str  # development开发环境 | staging测试环境 | production生产环境


@tool
def query_order(order_id: str) -> str:
    """
    根据订单ID查询订单详情
    Args:
        order_id: 订单ID

    Returns:

    """
    orders = {
        "ORDER_1001": "蓝牙耳机(299元),状态:已发货",
        "ORDER_1002": "手机壳(39元),状态:已签收",
    }
    return orders.get(order_id, f"未找到订单{order_id}")


@dynamic_prompt
def context_dynamic_prompt(request: ModelRequest) -> str:
    """
    结合state. store. Runtime Context 三个数据源动态生成提示词
    Args:
        request:

    Returns:

    """

    message_count = len(request.messages)
    store = request.runtime.store
    user_prefs = None
    if store is not None:
        user_prefs = store.get(("preferences",),request.runtime.context.user_id)

    user_role = request.runtime.context.user_role
    env = request.runtime.context.deployment_env

    base= "你是一个电商客服助手,帮助用户解决订单,退货,支付相关问题"

    if user_role =="admin":
        base+="\n,你拥有管理员权限,可以查看和修改所有用户的订单数护具"
    elif user_role == "customer":
        base+="\n,你只能查看和操作当前用户自己的订单信息,不可以访问其他用户的数据."
    else:
        base+="\n,你是一个匿名用户,只有只读权限,不能修改任何数据.如果用户要求修改,请告知需要管理员权限."

    if message_count>20:
        base+="\n,当前对话较长,请保持回复简洁,直接给出结论."

    if user_prefs and user_prefs.value.get("communication_style") == "温和":
        base += "\n,用户偏好温和的沟通方式,请使用礼貌,体贴的语气."

    if env =="production":
        base+="\n,当前是生产环境,进行数据修改操作时务必先确认用户身份."

    print(f"提示词 {base}")
    return base


store = InMemoryStore()
store.put(("preferences", ),"user_123", {"communication_style": "温和"})

agent = create_agent(
    model=deepseek_llm,
    tools=[query_order],
    middleware=[context_dynamic_prompt],
    context_schema=Context,
    store=store,
)



resp = agent.invoke(
    {"messages":[{"role":"user","content":"您好,我想查一下订单ORDER_1001"}]},
    context=Context(user_id="user_123", user_role="customer", deployment_env="production")
)
print(f"resp 输出 {resp['messages'][-1].content}")

print(f"============================================================================")


resp2 = agent.invoke(
    {"messages":[{"role":"user","content":"您好,我想查一下订单ORDER_1002"}]},
    context=Context(user_id="admin_123", user_role="admin", deployment_env="development")
)

print(f"resp2 输出 {resp2['messages'][-1].content}")

