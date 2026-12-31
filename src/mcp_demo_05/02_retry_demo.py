
"""
ToolMessage(content=[工具调用返回的错误信息], name='工具名称', id='ToolMessage唯一id', tool_call_id='工具调用请求id', status='error')
Agent调用MCP 工具出现错误时，自主决定是否重试：
"""
import asyncio
import inspect

from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient

from langchain_demo.my_llm import deepseek_llm


async def test_no_retry():
    client = MultiServerMCPClient(
        {
            "remote_server":{
                "transport": "http",
                "url": "http://127.0.0.1:18082/mcp",
            }
        },
    )

    tools = await client.get_tools()
    agent = create_agent(
        model=deepseek_llm,
        tools=tools,
    )

    resp = await agent.ainvoke({
        "messages":[{"role":"user","content":"帮我查一下u999的信息"}]
    })

    print("resp", resp)
    print(f"agent回答 {resp['messages'][-1].content}")

async def test_retry():
    client = MultiServerMCPClient(
        {
            "remote_server": {
                "transport": "http",
                "url": "http://127.0.0.1:18082/mcp",
            }
        },
    )
    tools = client.get_tools()
    print(f"第一次输出 {type(tools)}")  #<class 'coroutine'>
    if inspect.isawaitable(tools):
        tools = await tools
    print(f"再一次输出 {type(tools)}")  #<class 'list'>

    agent = create_agent(
        model=deepseek_llm,
        tools=tools,
    )

    resp = await agent.ainvoke({
        "messages": [{"role": "user", "content": "帮我查一下数据库中关于'空调'的信息"}]
    })

    print("resp", resp)
    print(f"agent回答 {resp['messages'][-1].content}")


if __name__ == '__main__':
    asyncio.run(test_no_retry())
    print("========================================================")
    asyncio.run(test_retry())
