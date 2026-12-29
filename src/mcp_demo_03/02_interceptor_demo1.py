import asyncio

from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.interceptors import MCPToolCallRequest

from langchain_demo.my_llm import deepseek_llm


# 定义一个日志拦截器
async def logging_interceptor(request: MCPToolCallRequest, handler):
    """
    记录每次工具调用的入参和返回结果
    :param requests:
    :param handler:
    :return:
    """

    print(f"[MCP]调用工具:{request.name}, 参数:{request.args}")
    result = await handler(request)
    print(f"[MCP]调用工具:{request.name}, 返回结果:{result}")
    return result


async def main():
    """
    创建MCP客户端 通过tool_interceptors参数传入拦截器
    :return:
    """
    client = MultiServerMCPClient(
        {
            "math": {
                "transport": "http",
                "url":"http://localhost:18001/mcp"
            }
        },
        tool_interceptors=[logging_interceptor]  # 传入拦截器列表 洋葱式嵌套方式执行
    )

    tools = await client.get_tools()
    print(f"已加载工具 :{[t.name for t in tools]}")

    agent = create_agent(
        deepseek_llm,
        tools
    )

    resp = await agent.ainvoke({
        "messages": [{"role": "user", "content": "请计算8x5的结果"}]
    })

    print(f"agent最终回复 {resp['messages'][-1].content}")


if __name__ == '__main__':
    asyncio.run(main())
