from dataclasses import dataclass

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import ModelRequest, dynamic_prompt, before_model, after_model
from langchain_core.tools import tool
from langgraph.runtime import Runtime
from pyasn1_modules.rfc3279 import prime_field

from langchain_demo.my_llm import deepseek_llm


# 在中间件内部访问Runtime


@dataclass
class Context:
    """
    每次调用的上下文信息
    """
    user_name:str
    user_role:str # "admin" | "customer"


@tool
def query_faq(keyword: str) -> str:
    """
    根据关键词查询常见问题解答
    :param keyword: 关键词
    :return:
    """
    faq = {
        "退货":"支持七天无理由退货,商品需要完好且包装齐全",
        "发货":"下单后48小时内发货"
    }

    for key in faq.keys():
        if key in keyword:
            return faq[key]
    return f"暂未找到关于{keyword}相关的FAQ条目"


@dynamic_prompt
def dynamic_system_prompt(request:ModelRequest)->str:
    """
    每次模型调用前,根据Runtime Context动态生成系统提示词
    :param request:
    :return:
    """
    ctx = request.runtime.context
    base_prompt = f"你是一个乐于助人的客服助手.当前在为用户{ctx.user_name}服务"
    if ctx.user_role == "admin":
        base_prompt += "你是一个管理员,可以查看和修改所有数据"
    elif ctx.user_role == "customer":
        base_prompt += "你可以帮用户查询订单,申请退款,修改收货地址"
    else:
        base_prompt += "你是一个客服助手,请根据用户问题给出友好的解答"

    return base_prompt


@before_model
def log_before_model(state: AgentState, runtime: Runtime[Context]) -> dict | None:
    """
    每次调用模型前记录日志,包含用户信息和线程标识
    :param state: 当前调用状态
    :param runtime: 运行时对象,包含用户信息和线程标识
    :return: 返回一个字典,包含用户信息和线程标识
    """
    user_name = runtime.context.user_name
    print(f"[Agent日志] 用户={user_name}, 开始调用模型...")
    return None  # 返回 None 表示不修改 State


@after_model
def log_after_model(state: AgentState, runtime: Runtime[Context]) -> dict | None:
    """
    每次调用模型后记录日志,包含用户信息和线程标识
    :param state: 当前调用状态
    :param runtime: 运行时对象,包含用户信息和线程标识
    :return: 返回一个字典,包含用户信息和线程标识
    """
    user_name = runtime.context.user_name
    print(f"[Agent日志] 用户={user_name}, 模型调用结束...")
    return None  # 返回 None 表示不修改 State



agent = create_agent(
    model=deepseek_llm,
    tools=[query_faq],
    middleware=[dynamic_system_prompt, log_before_model, log_after_model],
    context_schema=Context,
    system_prompt=""
)

result = agent.invoke(
    {
        "messages": [{"role": "user", "content": "您好,我想了解一下退货政策"}]
    },
    context=Context(user_name="张三", user_role="customer")
)


# print(f"result 输出内容 {result}")
print(f"result 最终输出内容 {result['messages'][-1].content}")


print("==="*30)


result2 = agent.invoke(
    {
        "messages": [{"role": "user", "content": "您好,我想了解一下退货政策"}]
    },
    context=Context(user_name="李四", user_role="admin")
)


# print(f"result2 输出内容 {result2}")
print(f"result2 最终输出内容 {result2['messages'][-1].content}")


# 1.@dynamic_prompt是最常用的中间件之一，允许根据每次调用的Runtime上下文动态构造系统提示词，实现"千人千面"的Agent行为。
# 2.@before_model和@after_model中间件可以直接接收Runtime作为参数，它们常用于日志、审计、权限校验等横切关注点。两个中间件的参数第一个是State，第二个是Runtime。
# 3.@before_model和@after_model中间件返回None表示不修改 State，返回dict则会合并到当前 State 中。


