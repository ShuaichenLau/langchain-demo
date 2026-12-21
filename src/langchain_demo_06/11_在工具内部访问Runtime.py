
"""
在工具内部访问Runtime, 通过在函数签名中生命ToolRuntime类型参数实心
模拟电商客服系统中根据客服偏好编写邮件并发送
"""
from dataclasses import dataclass


@dataclass
class Context:
    """
    每次agent调用时传入的用户相关信息
    """
    user_id:str
    user_name:str

