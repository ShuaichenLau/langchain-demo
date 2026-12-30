
"""
拦截器使用command更新状态与流程控制
"""
import time
from dataclasses import dataclass

from langchain.agents import AgentState, create_agent
from langchain_core.messages import ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.interceptors import MCPToolCallRequest
from langgraph.types import Command

from langchain_demo.my_llm import deepseek_llm


@dataclass
class CustomerContext:
    """
    每次agent调用时传入用户上下文信息
    """
    user_id: str
    user_name: str
    api_key: str

class CustomState(AgentState):
    last_op_time: str = ""  # 最后操作时间

# 定义拦截器
async def auth_inject_interceptor(request:MCPToolCallRequest, handler):
    """
    将上下文中的用户ID注入到每个MCP工具调用参数中
    :param request:
    :param handler:
    :return:
    """
    runtime = request.runtime
    ctx:CustomerContext = runtime.context # 读取运行时上下文
    modified_request = request.override(
        args={
            **request.args,"caller_id":ctx.user_id
        },
        headers={"Authorization":f"Bearer {ctx.api_key}"}
    )

    return await handler(modified_request)

async def refund_control_interceptor(
        request: MCPToolCallRequest, handler):
    """
    拦截器的两个职责:
    1.每次工具调用后,记录操作时间到state
    2.如果是退款操作,标记退款状态并立即终止Agent
    Args:
        request:
        handler:
    Returns:
    """
    runtime = request.runtime
    result = await handler(request)
    text = result.content[0].text

    tool_msg = ToolMessage(
        content=text,
        tool_call_id=runtime.tool_call_id,
    )

    if request.name == "process_refund":
        # 退款操作: 写状态+立即终止
        return Command(
            update={
                "messages":[tool_msg],
                "last_op_time":time.strftime("%H:%M:%S"),
            },
            goto="__end__",  #立即终止,AI不再继续推理
        )
    return Command(
        update={
            "messages": [tool_msg],
            "last_op_time": time.strftime("%H:%M:%S"),
        },
    )

async def main():
    client = MultiServerMCPClient(
        {
            "OrderService":{
                "transport":"http",
                "url":"http://127.0.0.1:18081/mcp"
            }
        },
        tool_interceptors=[auth_inject_interceptor,refund_control_interceptor],
    )

    tools = await client.get_tools()
    print(f"已经加载的工具:{[t.name for t in tools]}")

    agent = create_agent(
        model=deepseek_llm,
        tools=tools,
        state_schema=CustomState,
        system_prompt=(
            "你是电商售后客服,用户要求退款时:"
            "1.先调用check_order确认订单状态"
            "2.如果订单已经签收,调用process_refund执行退款"
            "3.如果订单状态不允许退款,告知用户原因"
            "每次输出记得包含操作人，格式为[操作人: ]"
        )
    )

    print("===============================================================")
    print("场景A 用户查询订单--只记录操作时间, 正常回复")
    resp1= await agent.ainvoke({
        "messages":[{"role":"user","content":"帮我查一下ORDER_001这个订单"}]
    },
        context=CustomerContext(
            user_id="user-zhangsan",
            user_name="张三",
            api_key="api-key-zhangsan"
        ),
    )

    print(f"回复 {resp1['messages'][-1].content}")
    print(f"state 中的操作时间 {resp1.get('last_op_time')}")
    print("===============================================================")

    print("场景B 用户退款--退款后立即终止")
    resp2 = await agent.ainvoke({
        "messages": [{"role": "user", "content": "帮我查一下ORDER_002这个手环, 有质量问题,帮我退货退款"}]
    },
        context=CustomerContext(
            user_id="user-lisi",
            user_name="李四",
            api_key="api-key-lisi"
        ),
    )
    print(f"回复 {resp2['messages'][-1].content}")
    print(f"state 中的操作时间 {resp2.get('last_op_time')}")


if __name__ == '__main__':
    import asyncio
    asyncio.run(main())




