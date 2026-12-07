# 当stream_mode设置为values模式时，每个步骤执行后，都会输出完整的状态信息，适用于每一步都要获取完整状态、状态持久化场景。

from typing import Any, Dict

import pymysql
from langchain.agents import create_agent
from langchain_core.tools import tool
from langgraph.checkpoint.mysql.pymysql import PyMySQLSaver

from langchain_demo.my_llm import deepseek_llm


@tool
def query_customer_data(customer_id: str) -> Dict[str, Any]:
    """
    查询客户信息
    Args:
        customer_id: 客户ID, 用于唯一标识客户

    Returns:
        包含客户基本信息的字典, 包括客户ID、姓名、等级、加入日期等

    """
    return {"name": "张三", "level": "VIP", "join_date": "2026-12-03"}


@tool
def check_order_history(customer_id: str) -> Dict[str, Any]:
    """
    检查客户历史订单
    Args:
        customer_id: 客户ID, 用于唯一标识客户

    Returns:
        包含客户历史订单的字典, 如总订单数、总花费等
    """
    return {"total_orders": 15, "total_spent": 1000.0}


@tool
def get_current_promotions() -> Dict[str, Any]:
    """
    获取当前可用促销活动

    Returns:
        包含当前可用促销活动的字典, 如活动名称、有效日期等

    """
    return {
        "promotions": [
            "老用户优惠", "会员专属折扣"
        ],
        "valid_date": "2027-07-01"
    }

# ==================== 业务落库 ====================
def save_chat_history(thread_id: str, messages: list) -> int:
    """把对话写进 chat_history 表（幂等：先建表）"""
    conn = pymysql.connect(
        host="127.0.0.1", port=13306, user="root", password="root",
        database="langchain_db", charset="utf8mb4", autocommit=True,
    )
    try:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS chat_history (
                    id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
                    thread_id VARCHAR(64) NOT NULL,
                    role VARCHAR(16) NOT NULL,
                    content MEDIUMTEXT NOT NULL,
                    msg_type VARCHAR(32) NOT NULL,
                    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    INDEX idx_thread (thread_id, id)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci
            """)
            rows = [
                (
                    thread_id,
                    {"HumanMessage": "user", "AIMessage": "assistant",
                     "ToolMessage": "tool", "SystemMessage": "system"}.get(
                        type(m).__name__, "other"),
                    str(m.content),
                    type(m).__name__,
                )
                for m in messages
            ]
            if rows:
                cur.executemany(
                    "INSERT INTO chat_history (thread_id, role, content, msg_type) "
                    "VALUES (%s, %s, %s, %s)",
                    rows,
                )
                return len(rows)
            return 0
    finally:
        conn.close()

# 配置mysql连接  tunnel
DB_URI = "mysql+pymysql://root:root@127.0.0.1:13306/langchain_db?charset=utf8mb4"
config = {"configurable": {"thread_id": "user_values_001"}}
# 生产环境配置
with PyMySQLSaver.from_conn_string(DB_URI) as checkpointer:
    # 自动创建数据库和表(首次运行)
    checkpointer.setup()

    agent = create_agent(
        model=deepseek_llm,
        system_prompt="你是一个专业的客户服务智能体,负责回答客户关于账户信息、订单历史和促销活动的问题。",
        checkpointer=checkpointer,
        tools=[query_customer_data, check_order_history, get_current_promotions],
    )
    questions = [
        "查询客户ID为cust123456的完整信息和可用优惠",
        "再查一次这个客户",
    ]

    prev_len = 0
    for q in questions:
        resp = agent.invoke({"messages": [{"role": "user", "content": q}]}, config)

        # ⭐ 关键：只落库"本轮新增"的消息
        msgs = resp["messages"]
        new_msgs = msgs[prev_len:]
        n = save_chat_history(config["configurable"]["thread_id"], new_msgs)
        print(f"\n问题: {q}")
        print(f"→ 新增 {len(new_msgs)} 条消息，落库 {n} 条，累计 {len(msgs)} 条")
        print(f"→ 回答: {str(resp['messages'][-1].content)[:80]}")
        prev_len = len(msgs)

        # for chunk in resp:
        #     print(chunk)
        #     print("--" * 30)
