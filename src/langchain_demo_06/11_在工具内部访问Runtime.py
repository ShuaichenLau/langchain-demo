
"""
在工具内部访问Runtime, 通过在函数签名中生命ToolRuntime类型参数实心
模拟电商客服系统中根据客服偏好编写邮件并发送
"""
from dataclasses import dataclass

from langchain.agents import create_agent

from langchain_core.tools import tool
from langgraph.prebuilt import ToolRuntime
from langgraph.store.memory import InMemoryStore

from langchain_demo.my_llm import deepseek_llm


@dataclass
class Context:
    """
    每次agent调用时传入的用户相关信息
    """
    user_id:str
    user_name:str

@tool
def fetch_user_preferences(runtime:ToolRuntime[Context])->str:
    """
    获取当前用户的邮件偏好设置(来自长期记忆 store)
    当需要了解用户希望在邮件中使用什么语气,什么格式时调用此工具
    :param runtime:
    :return:
    """
    user_id = runtime.context.user_id
    # 尝试从store(长期记忆)中读取已有偏好
    if runtime.store is not None:
        memory = runtime.store.get(("email_preferences"),user_id)
        if memory is not None:
            prefs = memory.value
            return (
                f"用户{runtime.context.user_name} 的邮件偏好:"
                f"语气+{prefs.get('tone','专业')}."
                f"签名格式={prefs.get('signature','标准')}"
            )

    return f"用户{runtime.context.user_name} 暂无特殊偏好,使用默认设置(专业语气,标准签名)"


@tool
def send_email(email_content: str, runtime: ToolRuntime[Context]) -> str:
    """
    向全部用户发送邮件
    :param email_content: 邮件内容
    :param runtime:
    :return:
    """
    user_name = runtime.context.user_name
    print(f"正在发送邮件给{user_name}，内容如下:")
    print(f"====================================================")
    print(email_content)
    print(f"====================================================")
    return f"邮件已发送给{user_name}"


store = InMemoryStore()
store.put(("email_preferences",),"user_001",{
    "tone":"亲切",
    "signature":"此致敬礼,客服小张",
})

agent = create_agent(
    model=deepseek_llm,
    tools=[fetch_user_preferences,send_email],
    context_schema=Context,
    store=store,
    system_prompt="你是一个电商客服助手,可以调用fetch_user_preferences工具获取用户邮件偏好设置,并使用send_email工具向全部用户发送邮件.",
)

result = agent.invoke({"messages": [{
    "role": "user",
    "content": "查看我的邮件偏好设置,然后给所有用户发送感谢邮件."
}]},
    context=Context(user_id="user_001", user_name="客服张三")
)


print(f"result输出 {result}")
print(f"result最终回复 {result["messages"][-1].content}")


# 1.代码中在工具中"runtime.context"获取Context配置, 通过"runtime.store"获取长期记忆
# 2.ToolRuntime[Context]的泛型参数Context对应了create_agent中context_schema声明的类型,这使得类型检查器(如mypy/pytight)能够在开发阶段就捕获潜在的类型错误

