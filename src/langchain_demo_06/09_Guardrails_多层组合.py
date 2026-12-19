
"""
单一[防护栏]很难覆盖所有安全需求, langchain允许将多个Middleware叠加到同一个Agent上,按照顺序执行,形成分层防御体系.
一个典型的组合策略是从外到内排列:先做轻量的确定性检查(关键词过滤/PII脱敏),再做人工审批,最后用模型二次检验

from langchain.agents import create_agent
from langchain.agents.middleware import (
    PIIMiddleware, HumanInTheLoopMiddleware,
    before_agent, after_agent
)

# 定义各个“防护栏”函数
# ...

agent = create_agent(
    model="gpt-5.4",
    tools=[search_tool, send_email_tool],
    middleware=[
        # 第1层：确定性输入过滤（before agent，速度快）
        content_input_filter,

        # 第2层：PII 保护（工具调用层面）
        pii_redact_middleware,

        # 第3层：敏感操作人工审批
        HumanInTheLoopMiddleware(interrupt_on={"send_email": True}),

        # 第4层：模型驱动的安全校验（after agent，兜底检查）
        content_output_review,
    ],
)
x

Middleware的执行顺序与生命顺序一致.一个用户请求会依次经过:
1. 关键词过滤 快速拦截明显违规的请求
2. PII脱敏:确保模型看不到也不会泄露敏感信息
3. 人工审批:设计敏感操作时暂停,等真人确认
4. 安全检验:用模型对最终输出做语义级审查

"""

