from dataclasses import dataclass

from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.interceptors import MCPToolCallRequest
from langgraph.store.memory import InMemoryStore

from langchain_demo.my_llm import deepseek_llm


@dataclass
class UserContext:
    user_id: str


async def personalize_interceptor(request: MCPToolCallRequest, handler):
    """
    从Store读取用户偏好,注入到搜索请求参数中
    Args:
        request:
        handler:
    Returns:
    """
    runtime = request.runtime
    store = runtime.store
    user_id = runtime.context.user_id

    prefs = store.get(("user_prefs",), user_id)

    if prefs and request.name == "search_product":
        modified_args = {
            **request.args,
            "language": prefs.value.get("language", "zh"),
            "region": prefs.value.get("region", "CN"),
            "limit": prefs.value.get("result_limit", 10)
        }
        print(f"[拦截器]为用户{user_id}应用偏好:{prefs.value}")
        return await handler(request.override(args=modified_args))
    return await handler(request)


async def main():
    store = InMemoryStore()
    store.put(("user_prefs",), "user1", {"language": "en", "region": "US", "result_limit": 2})
    store.put(("user_prefs",), "user2", {"language": "zh", "region": "CN", "result_limit": 10})
    client = MultiServerMCPClient(
        {
            "search:": {
                "transport": "http",
                "url": "http://localhost:18082/mcp"
            },
        },
        tool_interceptors=[personalize_interceptor],
    )
    tools = await client.get_tools()
    agent = create_agent(
        deepseek_llm,
        tools=tools,
        context_schema=UserContext,
        store=store,
        system_prompt="你是商品搜索助手,用户想搜什么就调用工具search_product"
    )

    print(f"============================================================")
    print(f"美国用户-Store数据 language=en, region=US, limit=2")
    resp1 = await agent.ainvoke(
        {
            "messages": [{"role": "user", "content": "搜一下手机"}]
        },
        context=UserContext(user_id="user1")
    )
    print(f"resp1 回复 {resp1['messages'][-1].content}")
    print(f"============================================================")

    print(f"============================================================")
    print(f"中国用户-Store数据 language=zh, region=CN, limit=10")
    resp2 = await agent.ainvoke(
        {
            "messages": [{"role": "user", "content": "搜一下手机"}]
        },
        context=UserContext(user_id="user2")
    )
    print(f"resp2 回复 {resp2['messages'][-1].content}")
    print(f"============================================================")


if __name__ == '__main__':
    import asyncio

    asyncio.run(main())
