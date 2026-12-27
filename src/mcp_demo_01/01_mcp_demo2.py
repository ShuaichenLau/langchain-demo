"""
agent端代码编写  使用MCP Server工具
包含stdio http两种通信方式
"""

from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient

from langchain_demo.my_llm import deepseek_llm


async def main():
    # 创建MCP client客户端,配置多个MCP server 信息
    client = MultiServerMCPClient(
        {
            "computer_server": {
                "transport": "stdio",
                "command": "C:\\Program Files\\Argus\\argus.exe",  # 当前环境的 python，跨机器自动正确
                "args": [
                    "--mcp"
                ],
                "env": {
                    "PYTHONIOENCODING": "utf-8",
                }
            },
        }
    )
    # 从多个Server中加载工具, 通过get_tools()方法将工具转化成langchian的工具格式
    tools = await client.get_tools()

    agent = create_agent(
        model=deepseek_llm,
        tools=tools,
    )

    pc_stats_resp = await agent.ainvoke(
        {"messages": [
            {
                "role": "user",
                "content": "电脑状态如何?有什么运行异常好和内存占用异常吗?"
            }
        ]}
    )

    print(f"pc_stats_resp输出: {pc_stats_resp}")
    print(f"====================================================")

    print(f"电脑状态是:{pc_stats_resp['messages'][-1].content}")


if __name__ == '__main__':
    import asyncio

    asyncio.run(main())
