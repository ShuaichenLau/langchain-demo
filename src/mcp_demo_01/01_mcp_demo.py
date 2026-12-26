"""
agent端代码编写  使用MCP Server工具
包含stdio http两种通信方式
"""

from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient
from pathlib import Path

from langchain_demo.my_llm import deepseek_llm

async def main():
    # 创建MCP client客户端,配置多个MCP server 信息
    client = MultiServerMCPClient(
        {
            "my_math_server": {
                "transport": "stdio",
                "command": "C:\\Users\\admin\\miniconda3\\envs\\langchain_v1.2\\python.exe",
                "args": ["D:\\Users\\admin\\PycharmProjects\\PythonProject\\src\\mcp_demo_01\\01_mcp_math_server.py"],
                "env":{
                    "PYTHONIOENCODING": "utf-8",
                }

            },
            "weather_server": {
                "transport": "http",
                "url": "http://127.0.0.1:8000/mcp/weather_server"

            }
        }
    )
    # 从多个Server中加载工具, 通过get_tools()方法将工具转化成langchian的工具格式
    tools = await client.get_tools()

    agent = create_agent(
        model=deepseek_llm,
        tools=tools,
    )

    math_resp = await agent.ainvoke(
        {"messages": [
            {
                "role": "user",
                "content": "2+2等于多少?"
            }
        ]}
    )

    weather_resp = await agent.ainvoke(
        {"messages": [
            {
                "role": "user",
                "content": "北京今天天气如何?"
            }
        ]}
    )

    # print(f"math_resp输出: {math_resp}")
    # print(f"weather_resp输出: {weather_resp}")

    print(f"数学计算结果是:{math_resp['messages'][-1].content}")
    print(f"查询天气结果是:{weather_resp['messages'][-1].content}")

if __name__ == '__main__':
    import asyncio
    asyncio.run(main())
