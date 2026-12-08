from langchain.agents import create_agent
from langchain.tools import tool, ToolRuntime
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.mysql.pymysql import PyMySQLSaver
from langgraph.store.memory import InMemoryStore
from langgraph.store.mysql import PyMySQLStore
from pydantic import BaseModel

from langchain_demo.my_llm import deepseek_llm


class UserContext(BaseModel):
    user_id: str


# 初始化一个内存存储store
store = InMemoryStore()
checkpointer = InMemorySaver()


@tool
def get_user_info(runtime: ToolRuntime[UserContext]) -> str:
    """
    从长期记忆中获取当前用户的信息
    Returns:
        str:用户的详细信息
    """
    store = runtime.store
    user_id = runtime.context.user_id

    user_data = store.get(("users",), user_id)

    if user_data:
        info = user_data.value
        return f"用户ID: {user_id}, 姓名: {info['name']}, 年龄: {info['age']}, 城市: {info['city']}, 爱好: {info['hobby']}"
    else:
        return f"用户ID: {user_id}, 信息不存在"


DB_URI = "mysql+pymysql://root:root@127.0.0.1:13306/langchain_db?charset=utf8mb4"

with (
    PyMySQLSaver.from_conn_string(DB_URI) as checkpointer,
    PyMySQLStore.from_conn_string(DB_URI) as store,
):
    checkpointer.setup()
    store.setup()

    store.put(
        ("users",),
        "user_123",
        {"name": "张三", "age": 25, "city": "上海", "hobby": "编程"},
    )
    store.put(
        ("users",),
        "user_456",
        {"name": "李四", "age": 30, "city": "北京", "hobby": "旅游"},
    )

    agent = create_agent(model=deepseek_llm,
                         tools=[get_user_info],
                         checkpointer=checkpointer,
                         store=store,
                         context_schema=UserContext,
                         )

    print("长期记忆的跨线程读取")
    result1 = agent.invoke({
        "messages": [{"role": "user",
                      "content": "我的个人信息是什么?"
                      }]},
        config={"configurable": {"thread_id": "user_001"}},
        context=UserContext(user_id="user_123"),
    )

    print(f"Agent回复: {result1['messages'][-1].content}\n")

    print("线程2 相同的用户 不同的线程")
    result2 = agent.invoke({
        "messages": [{"role": "user",
                      "content": "再告诉我一次我的信息?"
                      }]},
        config={"configurable": {"thread_id": "user_002"}},
        context=UserContext(user_id="user_123"),
    )

    print(f"Agent回复: {result2['messages'][-1].content}\n")

    print("线程3 用户456询问信息")
    result3 = agent.invoke({
        "messages": [{"role": "user",
                      "content": "我的信息是什么?"
                      }]},
        config={"configurable": {"thread_id": "user_003"}},
        context=UserContext(user_id="user_456"),
    )

    print(f"Agent回复: {result3['messages'][-1].content}\n")
