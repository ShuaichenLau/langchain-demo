

"""
拦截器访问runtime
拦截器注入运行时上下文 将用户身份自动传递给MCP工具

案例一 注入用户上下文 Context
"""
from dataclasses import dataclass

from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.interceptors import MCPToolCallRequest

from langchain_demo.my_llm import deepseek_llm


@dataclass
class CustomerContext:
    """
    每次agent调用时传入用户上下文信息
    """
    user_id: str
    user_name: str
    api_key: str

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



async def main():
    client = MultiServerMCPClient(
        {
            "order":{
                "transport":"http",
                "url":"http://127.0.0.1:18081/mcp"
            }
        },
        tool_interceptors=[auth_inject_interceptor]
    )

    tools = await client.get_tools()
    print(f"已经加载的工具:{[t.name for t in tools]}")

    agent = create_agent(
        model = deepseek_llm,
        tools = tools,
        context_schema=CustomerContext,
        system_prompt="你是电商客服助手,用户查询订单时调用query_order. 要求退款时调用submit_refund."
                      "每次输出记得包含操作人"
    )
    print("===================================")

    resp = await agent.ainvoke({
        "messages": [{"role": "user", "content": "帮我查询一下ORDER_001的订单"}]
    },
        context=CustomerContext(
            user_id="user-zhangsan",
            user_name="张三",
            api_key="api-key-zhangsan"
        ),
    )
    print(resp)
    print(f"回复:{resp['messages'][-1].content} \n")
    print("===================================")

    resp1 = await agent.ainvoke({
        "messages": [{"role": "user", "content": "帮我查询一下ORDER_001的订单,要求退款, 退款原因是商品质量问题"}]
    },
        context=CustomerContext(
            user_id="user-lisi",
            user_name="李四",
            api_key="api-key-lisi"
        ),
    )
    print(resp1)
    print(f"回复:{resp1['messages'][-1].content} \n")

if __name__ == '__main__':
    import asyncio
    asyncio.run(main())


