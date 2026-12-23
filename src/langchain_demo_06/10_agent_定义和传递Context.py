


"""
Runtime运行时与Agent上下文

创建Agent时,通过context_schema参数定义上下文的类型结构.调用Agent时,通过Context参数传入工具的上下文实例
"""
from dataclasses import dataclass

from langchain.agents import create_agent
from langchain_core.tools import tool
from langgraph.prebuilt import ToolRuntime

from langchain_demo.my_llm import deepseek_llm


@dataclass
class Context:
    """
    每次Agent调用时传入的静态配置信息
    """
    user_name :str
    user_role :str

@tool
def query_my_orders(runtime:ToolRuntime[Context])->str:
    """
    查询当前用户的订单列表.当用户想了解自己的订单状态时使用此工具
    Args:
        runtime:

    Returns:

    """
    user_name = runtime.context.user_name
    print(f"[工具内部] 查询用户{user_name}")
    print(f"[工具内部] 查询用户{user_name}的订单...")
    return f"[工具返回] 用户{user_name}的订单:ORD-101(已发货), ORD-102(待付款)"

@tool
def get_user_profile(runtime:ToolRuntime[Context])->str:
    """
    获取当前用户的个人档案信息,包括会员等级和积分
    Args:
        runtime:

    Returns:

    """
    user_name = runtime.context.user_name
    user_role = runtime.context.user_role
    print(f"[工具内部] 获取用户{user_name}的个人档案信息...")
    return f"[工具返回] 用户{user_name}的个人档案信息:角色{user_role},会员等级:VIP, 积分1000"

agent = create_agent(
    model=deepseek_llm,
    tools=[query_my_orders,get_user_profile],
    context_schema=Context,
    system_prompt="你是一个电商客服助手,帮助用户查询订单和个人信息"
)

result = agent.invoke(
    {"messages":[{"role":"user","content":"帮我查一下我的订单状态"}]},
    context=Context(user_name="张三",user_role="customer",),
)

print(f"AI回复 {result["messages"][-1].content}")

print(f"======================================================================")


result1 = agent.invoke(
    {"messages":[{"role":"user","content":"查看我的个人档案"}]},
    context=Context(user_name="李四",user_role="admin",),
)

print(f"AI回复 {result1["messages"][-1].content}")




"""
代码中是通过Python的dataclass进行定义上下文对象，Dataclass是Python 3.7引入的一个装饰器，用于简化数据存储类的定义。
也可以使用Pydantic 模型来定义，Pydantic使用 Python 的 Pydantic 库定义强类型数据模型,支持复杂嵌套结构。还可以直接传入dict这种K,V格式的数据作为context。

在create_agent中使用context_schema参数来指定Context定义的类型，如果context是dict类型可以省略该参数。

同一个Agent实例可以在不同调用中传入不同的 Context，这在多租户场景中（每个用户有不同的参数、权限等）十分关键。

Context 的内容在一次调用内是稳定的，不应被 Agent 在执行过程中修改——它是只读的静态配置。

"""



