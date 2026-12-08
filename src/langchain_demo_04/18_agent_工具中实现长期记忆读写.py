import uuid
from typing import Literal

from langchain.agents import create_agent
from langchain.tools import tool, ToolRuntime
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from pydantic import BaseModel, Field

from langchain_demo.my_llm import deepseek_llm


class UserContext(BaseModel):
    user_id: str


# 定义工具输入的类型
class userPreference(BaseModel):
    category: Literal["color", "food", "music"] = Field(description="用户偏好类别,必须是color, food, music")
    preference: str = Field(description="具体偏好内容,如'红色','中国美食'等等")


# 初始化一个内存存储store
store = InMemoryStore()
checkpointer = InMemorySaver()


@tool(args_schema=userPreference)
def save_user_preference(category: str, preference: str, runtime: ToolRuntime) -> str:
    """
    将用户偏好保存到长期记忆中.
    Args:
        category:用户偏好类别 必须是 "color","food","music"中的一个
        preference: 具体偏好内容, 如'红色','中国美食'等等
        runtime: 包含长期记忆存储和上下文

    Returns:
        str:操作结果描述
    """

    user_id = runtime.context.user_id
    namespace = (user_id, "preferences")

    # 生成uuid作为记忆ID
    memory_id = str(uuid.uuid4())
    # uuid.uuid4是函数对象本身，不是调用结果：

    memory_value = {
        "category": category,
        "preference": preference,
    }
    # 保存到长期记忆中
    runtime.store.put(namespace, memory_id, memory_value)
    print(f"用户偏好已保存: {category}, {preference}")
    return f"用户偏好已保存: {category}, {preference}"


@tool
def get_user_info(runtime: ToolRuntime) -> str:
    """
    从长期记忆中获取当前用户的信息
    Returns:
        str:用户的详细信息
    """
    user_id = runtime.context.user_id

    memories = runtime.store.search((user_id, "preferences"))
    if not memories:
        return f"您还没有保存过偏好"

    print("memories:", memories)

    preferences_list = []
    for men in memories:
        pref = men.value
        preferences_list.append(f"-种类: {pref['category']}, 偏好: {pref['preference']}")

    return f"你的偏好有：\n" + "\n".join(preferences_list)



agent = create_agent(model=deepseek_llm,
                     tools=[save_user_preference, get_user_info],
                     checkpointer=checkpointer,
                     store=store,
                     context_schema=UserContext, )
print("===完整演示 长期记忆的写入与跨线程读取")

print("第一轮线程 用户保存偏好")
result1 = agent.invoke({
    "messages": [{"role": "user",
                  "content": "请记住我最喜欢的颜色是蓝色"
                  }]},
    config= {"configurable": {"thread_id": "user_011"}},
    context=UserContext(user_id="current_user"),
)
print(f"Agent回复: {result1['messages'][-1].content}\n")

print("第二轮(同一线程):用户保存食物偏好")
result2 = agent.invoke({
    "messages": [{"role": "user",
                  "content": "请记住我最喜欢的食物是香蕉"
                  }]},
    config= {"configurable": {"thread_id": "user_011"}},
    context=UserContext(user_id="current_user"),
)
print(f"Agent回复: {result2['messages'][-1].content}\n")

print("第三轮(新的线程):查询我所有的偏好")
result2 = agent.invoke({
    "messages": [{"role": "user",
                  "content": "please, 请告诉我喜欢什么颜色和食物"
                  }]},
    config= {"configurable": {"thread_id": "user_012"}},
    context=UserContext(user_id="current_user"),
)
print(f"Agent回复: {result2['messages'][-1].content}\n")

print("直接验证 从长期记忆存储中读取数据")

color_memories = store.search(("current_user", "preferences"))
print("color_memories",color_memories)
print(f"长期记忆中存储的颜色偏好是: {[mem.value for mem in color_memories if mem.value['category'] == 'color']}")

food_memories = store.search(("current_user", "preferences"))
print(f"长期记忆中存储的食物偏好是: {[mem.value for mem in food_memories if mem.value['category'] == 'food']}")
