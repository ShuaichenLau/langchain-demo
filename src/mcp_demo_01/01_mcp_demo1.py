"""
agent端代码编写  使用MCP Server工具
包含stdio http两种通信方式
"""
import sys

from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient
from pathlib import Path

from langchain_demo.my_llm import deepseek_llm

# 用脚本自身所在目录定位 server 脚本，避免依赖当前工作目录
BASE_DIR = Path(__file__).resolve().parent


async def main():
    # 创建MCP client客户端,配置多个MCP server 信息
    client = MultiServerMCPClient(
        {
            "my_math_server": {
                "transport": "stdio",
                "command": sys.executable,  # 当前环境的 python，跨机器自动正确
                #"args": ["D:/PyCharmSpace/LangChainV1.2Project/08_mcp/quick_start/math_server.py"],# MCP Server 脚本的绝对路径
                "args": [str(BASE_DIR / "01_mcp_math_server.py")],  # 必须是 list！
                "env": {
                    "PYTHONIOENCODING": "utf-8",
                }
            },
            "weather_server": {
                "transport": "http",
                "url": "http://127.0.0.1:8000/mcp/weather_server"
            },
            "computer_server": {
                "transport": "stdio",
                "command": "C:\\Program Files\\Argus\\argus.exe",  # 当前环境的 python，跨机器自动正确
                "args": ["--mcp"],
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

    math_resp = await agent.ainvoke(
        {"messages": [
            {
                "role": "user",
                "content":
                    "2+2等于多少?\n"
                    "4*4等于多少?\n"
                    "16*16等于多少?\n"
                    "5减3等于多少?\n"
                    "3除以2等于多少?\n"
            }
        ]},
    )

    weather_resp = await agent.ainvoke(
        {"messages": [
            {
                "role": "user",
                "content": "北京今天天气如何?"
            }
        ]}
    )

    pc_stats_resp = await agent.ainvoke(
        {"messages": [
            {
                "role": "user",
                "content": "电脑状态如何?"
            }
        ]}
    )


    # print(f"math_resp输出: {math_resp}")
    # print(f"weather_resp输出: {weather_resp}")

    print(f"数学计算结果是:{math_resp['messages'][-1].content}")
    print(f"查询天气结果是:{weather_resp['messages'][-1].content}")
    print(f"电脑状态是:{pc_stats_resp['messages'][-1].content}")


if __name__ == '__main__':
    import asyncio
    asyncio.run(main())
