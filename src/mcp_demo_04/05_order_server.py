

"""
订单服务 MCP Server
提供订单查询和退款工具 工具接受caller_id参数(由客户端拦截器自动注入)
"""
import json

from fastmcp import FastMCP

mcp = FastMCP("OrderService")

ORDERS={
    "ORDER_001":{"product":"无线耳机","status":"已签收","amount":299},
    "ORDER_002":{"product":"智能手环","status":"已发货","amount":399},
    "ORDER_003":{"product":"无线耳机电","status":"已签收","amount":499},
    "ORDER_004":{"product":"下面手气","status":"待发货","amount":1299},
}

@mcp.tool
async def check_order(order_id:str,caller_id:str = "")->str:
    """
    查询订单状态,返回订单的商品, 状态和金额
    caller_id由系统自动注入
    Args:
        order_id:

    Returns:
    """
    order = ORDERS.get(order_id)
    if order is None:
        return f"error 错误,未找到订单{order_id}"
    else:
        return (f"order {order_id} 状态 {order['status']}, 商品 {order['product']}, 金额 {order['amount']}元"
                f"操作人:{caller_id}")



@mcp.tool
async def process_refund(order_id:str,caller_id:str = "")->str:
    """
    执行退款操作,仅状态为'已签收'的订单可以退款
    caller_id由系统自动注入
    Args:
        order_id:

    Returns:
    """
    order = ORDERS.get(order_id)
    if order is None:
        return f"error 退款错误,未找到订单{order_id}"
    elif order["status"] != "已签收":
        return f"error 退款错误,订单{order_id}未签收,无法申请退款"
    else:
        ORDERS[order_id]["status"] = "已退款"
        return (f"order {order_id} 状态 {order['status']}, 商品 {order['product']}, 金额 {order['amount']}元"
                f"操作人:{caller_id}")

@mcp.tool
async def query_order(order_id:str, caller_id:str = "")->str:
    """
    查询指定订单的详细信息, caller_id由系统自动注入
    :param order_id:
    :param caller_id:
    :return:
    """
    order = ORDERS.get(order_id)
    if order is None:
        return f"error 错误,未找到订单{order_id}"
    else:
        return (f"order {order_id} 详细信息 {json.dumps(order)}"
                f"操作人:{caller_id}")

@mcp.tool
async def submit_refund(order_id:str, reason:str,caller_id:str = "")->str:
    """
    提交退款申请,caller_id由系统自动注入
    :param order_id:
    :param reason:
    :param caller_id:
    :return:
    """
    order = ORDERS.get(order_id)
    if order is None:
        return f"error 错误,未找到订单{order_id}"
    elif order["status"] != "已签收":
        return f"error 错误,订单{order_id}未签收,无法申请退款"
    else:
        return (f"退款申请已经提交,订单ID:{order_id},退款原因:{reason}, "
                f"退款金额:{order['amount']}"
                f"操作人:{caller_id}")

if __name__ == '__main__':
    mcp.run(
        transport="http",
        host="0.0.0.0",
        port=18081,
        log_level="DEBUG",
        # debug=True
    )
