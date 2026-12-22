


"""
工具太多会压垮模型(上下文过载导致错误增加),工具太少则功能不足.
动态工具选择让agent根据当前用户状态,权限,对话阶段等条件,灵活调整可选工具集

案例: 电商场景中根据用户角色和认证状态过滤工具
"""
from dataclasses import dataclass
from typing import Callable

from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call, ModelRequest, ModelResponse
from langchain_core.tools import tool
from langgraph.prebuilt import ToolRuntime

from langchain_demo.my_llm import deepseek_llm


@dataclass
class Context:
    user_role:str #admin/customer

@tool
def query_order_status(order_id:str,runtime:ToolRuntime[Context])->str:
    """
    查询指定订单的当前状态
    Args:
        order_id:
        runtime:

    Returns:

    """
    return  f"订单{order_id}的状态:已发货, 查询人角色:{runtime.context.user_role}"

@tool
def cancel_order(order_id:str,runtime:ToolRuntime[Context])->str:
    """
    取消指定订单并退款.仅管理员可以操作
    Args:
        order_id:
        runtime:

    Returns:

    """
    return  f"订单{order_id}的状态:已取消, 退款已处理, 查询人角色:{runtime.context.user_role}"

@tool
def view_all_orders(runtime:ToolRuntime[Context])->str:
    """
    查看系统中所有订单,仅管理员可以操作
    Args:
        runtime:

    Returns:

    """
    return f"系统订单总数: 1250笔, 查询人角色:{runtime.context.user_role}"

@wrap_model_call
def role_based_tool_filter(
        request:ModelRequest,
        handler:Callable[[ModelRequest],ModelResponse],
)->ModelResponse:
    """
    根据用户角色董涛过滤工具列表
    注意:
        -所有工具在create_agent中全量注册(Agent指导每个工具怎么执行)
        -中间件根据角色裁剪request.tools,控制模型实际"看到"哪些工具
        -管理员看到3个工具,普通用户只看到1个->减少上下文token占用
    Args:
        request:
        handler:

    Returns:

    """
    user_role = request.runtime.context.user_role
    if user_role =="admin":
        pass
    else:
        allowed = {"query_order_status"}
        filtered = [tool for tool in request.tools if tool.name in allowed]
        request = request.override(tools=filtered)
    return handler(request)


if __name__ == '__main__':
    agent = create_agent(
        model=deepseek_llm,
        tools=[query_order_status, cancel_order, view_all_orders],
        middleware=[role_based_tool_filter],
        context_schema=Context,
        system_prompt="你是一个电商客服助手,帮助用户处理商品查询和订单管理.",
    )

    print(f"==========================================================================")
    resp = agent.invoke(
        {"messages":[{"role":"user","content":"你可以调用的工具有哪些?"}]},
        context=Context(user_role="customer")
    )
    print(f"resp 响应内容:{resp['messages'][-1].content}")
    print(f"==========================================================================")
    resp2 = agent.invoke(
        {"messages":[{"role":"user","content":"你可以调用的工具有哪些?"}]},
        context=Context(user_role="admin")
    )
    print(f"resp 响应内容:{resp2['messages'][-1].content}")




































