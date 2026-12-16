print("hello")

"""



PII（Personally Identifiable Information，个人身份信息）检测是合规场景下的核心需求，尤其在医疗、金融等受监管行业中。
LangChain 提供了内置的 PII 检测中间件(PIIMiddleware)，能够自动识别和处理电子邮件、信用卡号、IP 地址等常见敏感信息。

... ...
agent = create_agent(
    model="gpt-5.4",
    tools=[customer_service_tool, email_tool],
    middleware=[
        # 对用户输入中的邮件地址做脱敏
        PIIMiddleware(
            pii_type="email",
            strategy="redact",
            apply_to_input=True,
            apply_to_output=False,
            apply_to_tool_results=False,
        ),
        # 对用户输入中的信用卡号做掩码
        PIIMiddleware(
            pii_type="credit_card",
            strategy="mask",
            apply_to_input=True,
        ),
        # 对 API Key 做阻断处理
        PIIMiddleware(
            pii_type="api_key",
            detector=r"sk-[a-zA-Z0-9]{32}",
            strategy="block",
            apply_to_input=True,
        ),
    ],
)

result = agent.invoke({
    "messages": [{
        "role": "user",
        "content": "我的邮箱是zs@example.com ,信用卡是 5105-1051-0510-5100"
    }]
})
... ...



"""