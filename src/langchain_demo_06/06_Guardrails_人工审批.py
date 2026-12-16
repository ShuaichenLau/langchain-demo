


# 对于涉及金融交易、数据删除、对外发送通知等高影响操作，最安全的做法莫过于让真人做最终确认。
# LangChain的HumanInTheLoopMiddleware提供了这一能力：Agent 在执行敏感工具前会自动暂停，等待人工审批后才能继续。

# 这个机制依赖LangGraph的Checkpointer（检查点）来实现状态持久化——Agent 在中断点保存当前状态，恢复时从同一检查点继续执行。





"""
案例:电商后台管理系统-高危操作人工审批
功能:对退款/改价等敏感操作设置人工审批流程
前置准备：
    1. 安装依赖: pip install langgraph-checkpoint-mysql pymysql
    2. 创建MySQL数据库: CREATE DATABASE langchain_guardrails_db;
"""
from langchain_core.tools import tool

ORDER_DATABASE = {
    "ORD001":{"user":"张三","product":"iPhone 18 Pro MAX", "amount":6999,"status":"已发货"},
    "ORD002":{"user":"李四","product":"iPhone 17 Pro MAX", "amount":5999,"status":"待发货"},
    "ORD003":{"user":"王五","product":"iPhone 16 Pro MAX", "amount":4999,"status":"已发货"},
    "ORD004":{"user":"赵六","product":"iPhone 15 Pro MAX", "amount":3999,"status":"待发货"},
}

@tool
def query_order(order_id:str)->str:
    """
    查询订单基本信息
    Args:
        order_id:

    Returns:

    """
    order = ORDER_DATABASE.get(order_id, "未找到该订单")
    return f"订单{order_id}信息:{order}"

