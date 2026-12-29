"""
agent端代码编写  使用MCP Server工具
包含stdio http两种通信方式
"""
import httpx
import requests
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_mcp_adapters.client import MultiServerMCPClient

from langchain_demo.env_utils import AMAP_KEY
from langchain_demo.my_llm import zenmux_gemini_llm


@tool("get_my_public_ip")
async def get_my_public_ip() -> str:
    """获取本机当前的公网 IP（IPv4）。在需要做 IP 归属地/天气定位前先调用它。"""
    async with httpx.AsyncClient(timeout=10) as c:
        r = await c.get("https://api.ipify.org?format=json")
        return r.json()["ip"]

@tool("get_weather")
async def get_weather(location: str) -> str:
    """获取指定城市的实时天气信息。"""
    print(f"location 参数是 {location}")
    try:
        resp = requests.get(
            f"https://wttr.in/{location}",
            params={"format": "j1", "lang": "zh"},
            timeout=10,
            headers={"User-Agent": "curl/8.0"},   # wttr.in 对 UA 敏感，必须带
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        return f"查询{location}天气失败：{e}"

    cur = data["current_condition"][0]
    desc = cur["lang_zh"][0]["value"] if cur.get("lang_zh") else cur["weatherDesc"][0]["value"]
    return (
        f"{location}当前天气：{desc}，"
        f"气温 {cur['temp_C']}°C（体感 {cur['FeelsLikeC']}°C），"
        f"湿度 {cur['humidity']}%，"
        f"风速 {cur['windspeedKmph']} km/h，"
        f"能见度 {cur['visibility']} km。")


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
            "qianyu-mcp-public": {
                "transport": "http",
                "url": "https://aicloud.amap.com/rest/api/qianyu/mcp",
                # "type": "http",
                "headers": {
                    "key": AMAP_KEY,
                    "X-Qianyu-Channel": "DATAAPI_MCP"
                }
            }
        }
    )
    # 从多个Server中加载工具, 通过get_tools()方法将工具转化成langchian的工具格式
    tools = await client.get_tools()
    print(f"共 {len(tools)} 个工具")
    for t in tools:
        print(" -", t.name, "|", (t.description or "").split("\n")[0][:100])

    agent = create_agent(
        # model=deepseek_llm,
        model=zenmux_gemini_llm,
        # mcptools + langchian tooks
        tools=[*tools,get_weather,get_my_public_ip],
    )

    pc_stats_resp = await agent.ainvoke(
        {"messages": [
            {
                "role": "user",
                "content": "电脑状态如何?有什么运行异常好和内存占用异常吗?"
                           "帮我查询一下当前IP是什么?"
                           "然后帮我查询一下北京通州的天气."
            }
        ]}
    )

    print(f"pc_stats_resp输出: {pc_stats_resp}")
    print(f"====================================================")

    print(f"电脑状态是:{pc_stats_resp['messages'][-1].content}")

if __name__ == '__main__':
    import asyncio
    asyncio.run(main())
