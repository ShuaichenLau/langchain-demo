"""
MCP Client 客户端
客户端只需将 Token 放入 headers 即可完成认证，无需理解 JWT 内部结构。
"""
from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient

from langchain_demo.my_llm import deepseek_llm

JWT_TOKEN = "eyJ0eXAiOiJKV1QiLCJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJhZ2VudC0wMTEiLCJpc3MiOiJteS1jb21wYW55LWF1dGgtc2VydmVyIiwiaWF0IjoxNzk4NTQ3NDM2LCJleHAiOjE3OTg1NTEwMzYsImF1ZCI6ImludGVybmFsLW1jcC1zZXJ2ZXIifQ.BWvT1SDbbVYC2MaFFE0bWCJbmuPtq4HfqPDiGqFR6E0mCZdT2Uhq9o5vtKxOorkzHaYPa_i1XTBw8dUymYWcks_U1kBtkpEdr-LX5hUiQAaiyG6N1QHImuEZ_leN4xiP88NRTAlBLeIHiw-jbLbcnp0c_1r0RK25PTgkQtn8YxHMoWeMc7foGS9_cgsqgjuGdJmbTw_z-dftaj4re6_uc2Oi8rAGHNST8z2odvYllT5RRp_qKzVjbunDLqf3r9GmbZVNoMwUmE-j1L2sdo58isZZdrsJiTS2BIA7gLerZnL8ZdQ6Cgb_sEQUFF8Edbw4aUfR-TvbUKCXHa4VJlYH-A"


async def main():
    client = MultiServerMCPClient(
        {
            "internal-tools":{
                "transport":"http",
                "url":"http://127.0.0.1:18000/mcp",
                "headers":{"Authorization":f"Bearer {JWT_TOKEN}"}
            }
        }
    )

    tools = await client.get_tools()

    agent = create_agent(
        deepseek_llm,tools
    )

    resp =await agent.ainvoke({
        "messages":[{"role":"user","content":"帮我查一下员工E001的信息"}]
    })

    print(f"agent回复 {resp['messages'][-1].content}")

    print("=============================================")
    resp1 = await agent.ainvoke({
        "messages": [{"role": "user", "content": "技术部门的预算使用情况如何?"}]
    })
    print(f"agent回复 {resp1['messages'][-1].content}")



if __name__ == '__main__':
    import asyncio
    asyncio.run(main())
