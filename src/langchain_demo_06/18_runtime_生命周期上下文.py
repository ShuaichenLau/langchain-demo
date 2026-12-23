from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware

# 内置的 SummarizationMiddleware 自动处理对话摘要
agent = create_agent(
    model="gpt-4o",
    tools=[],
    middleware=[
        SummarizationMiddleware(
            model="gpt-4o-mini",           # 使用更便宜的模型做摘要
            trigger={"tokens": 4000},       # 对话总 token 超过 4000 时触发
            keep={"messages": 20},          # 保留最近 20 条消息不变
        ),
    ],
    system_prompt="你是一个客服助手。",
)

