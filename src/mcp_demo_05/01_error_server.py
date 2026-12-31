import random

from fastmcp import FastMCP


"""
调用工具错误处理

MCP Server ---  演示工具报错重试与不重试
"""

mcp = FastMCP("我的MCP服务")

USERS = {
    "U001": "张三",
    "U002": "李四",
    "U003": "王五",
}
@mcp.tool
def get_user(user_id:str)->str:
    """
    根据用户ID查询用户信息
    :param user_id:
    :return:
    """
    if user_id not in USERS:
        raise ValueError(f"用户ID:{user_id}不存在, 请确认ID是否正确")
    return f"用户ID:{user_id}对应的用户是{USERS[user_id]}"

@mcp.tool
def search_databases(keyword:str)->str:
    """
    数据库查询工具
    :param keyword:
    :return:
    """
    if random.random() < 0.3:
        return f"查询成功,找到与'{keyword}'相关的10条记录"
    else:
        raise RuntimeError("网络波动了,数据库连接超时,重试一次即可")

if __name__ == '__main__':
    mcp.run(
        transport="http",
        host="0.0.0.0",
        port=18082,
    )