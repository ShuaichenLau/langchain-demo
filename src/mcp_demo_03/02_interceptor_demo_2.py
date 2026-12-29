from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient

from langchain_demo.my_llm import deepseek_llm


async def outer(request, handler):
    print(" 外层 :before")
    result= await handler(request)
    print(" 外层 :after")
    return result

async def inner(request, handler):
    print(" 内层 :before")
    result= await handler(request)
    print(" 内层 :after")
    return result


async def main():
    client = MultiServerMCPClient(
        {
            "math": {
                "transport": "http",
                "url": "http://localhost:18001/mcp"
            }
        },
        tool_interceptors=[outer, inner] # 传入拦截器列表 , 执行顺序为 outer → inner
    )

    tools = await client.get_tools()

    print(f"已加载工具  {[t.name for t in tools]}")

    agent = create_agent(
        deepseek_llm,
        tools
    )

    response = await agent.ainvoke({
        "messages": [{"role": "user", "content": "请计算8x5的结果"}]
    })

    print(f"agent最终回复 {response['messages'][-1].content}")

if __name__ == '__main__':
    import asyncio
    asyncio.run(main())
