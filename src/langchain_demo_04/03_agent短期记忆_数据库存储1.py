from langchain.agents import create_agent
from langchain_core.tools import tool
from langgraph.checkpoint.mysql.pymysql import PyMySQLSaver
from langgraph.store.mysql import PyMySQLStore

from demo.out_resp import analyze_state
from langchain_demo.my_llm import deepseek_llm


@tool
def get_user_info(name: str) -> str:
    """根据姓名获取用户信息
    Args:
        name (str): 要查询的用户姓名
    Returns:
        str: 包含用户信息的字符串
    """

    user_db = {
        "张三": {"age": 29, "hobby": "篮球,旅游"},
        "李四": {"age": 22, "hobby": "篮球,电脑"},
        "王五": {"age": 18, "hobby": "电影,读书"},
    }

    info = user_db.get(name, {"age": "未知", "hobby": "未知"})
    return f"姓名{name}，年龄{info['age']}，爱好{info['hobby']}"


# 配置mysql连接  tunnel
DB_URI = "mysql+pymysql://root:root@127.0.0.1:13306/langchain_db?charset=utf8mb4"

# 生产环境配置
with (
    PyMySQLSaver.from_conn_string(DB_URI) as checkpointer,
    PyMySQLStore.from_conn_string(DB_URI) as store
):
    # 自动创建数据库和表(首次运行)
    checkpointer.setup()
    store.setup()
    # 3. 预先在长期记忆中存储一些用户信息
    store.put(("users",),  # 命名空间：用户数据
              "user_123",  # 键：用户ID
              {"name": "张三", "age": 28, "city": "北京", "hobby": "编程、阅读"},  # 值：用户信息
              )
    store.put(("users",), "user_456", {"name": "李四", "age": 32, "city": "上海", "hobby": "旅游、摄影"}, )

    agent = create_agent(
        model=deepseek_llm,
        checkpointer=checkpointer,
        tools=[get_user_info],
    )
    # 配置对话
    config = {"configurable": {"thread_id": "user_001"}}
    # 先获取状态
    print(agent.get_state(config))

    resp = agent.invoke({
        "messages": [{
            "role": "user",
            "content": "我是张三,你知道我的年龄和爱好是什么"
        }]
    }, config)

    resp = agent.invoke({
        "messages": [{
            "role": "user",
            "content": "你知道我是谁吗? 请介绍一下我"
        }]
    }, config)

    analyze_state(resp)
