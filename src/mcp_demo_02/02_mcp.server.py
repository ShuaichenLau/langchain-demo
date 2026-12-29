"""
MCP Server服务端

"""
from fastmcp import FastMCP
from fastmcp.server.auth import JWTVerifier


PUBLIC_KEY = """-----BEGIN PUBLIC KEY-----
MIIBIjANBgkqhkiG9w0BAQEFAAOCAQ8AMIIBCgKCAQEAp/Cdwx+zqKKFaBrtvreI
QBDnZh70SUtGLnM5jdteMkAFXZiLmpBZxTL95QsdPxm0t0U8PrmMF1SloE4P3O+3
1ZNTuwHgQ2SSZeQ10/OqAJ4Bo9qVXGirzWrXaxHZ1l9i5T5vX/nzZw6WvTnh+GOY
bKezNgsmqIS/IHTma3b0Hk44GP55ZCQw0+Ow7bqqqZgkn420hEAdD3Na+JB8a88O
kR487IfjxsstteTNph9BBx0BYlEH7znZSDIQM0IJCgMTCo619ZEOZVn8DfnuAS1A
0RDSwPQ6208GK4MxWHCw36B9kzOAkaWsCTSw56e30oOieBkFDpdmAuTIXc/trUDm
XwIDAQAB
-----END PUBLIC KEY-----"""

# 2. 创建 JWTVerifier 认证提供方
auth = JWTVerifier(
    public_key=PUBLIC_KEY,              # 用这个公钥验证 JWT 签名
    issuer="my-company-auth-server",    # 只接受由此签发方签发的 Token，这里要与 01_gen_token.py 中的 issuer 一致
    audience="internal-mcp-server",     # 只接受签发给本服务的 Token，这里要与 01_gen_token.py 中的 audience 一致
    algorithm="RS256",                  # 签名算法，需与签发时一致
)
# 3.创建带认证的MCP服务器
mcp = FastMCP(
    "Internal Tools Server",
    auth=auth,
)


# 模拟的企业数据
EMPLOYY_DB={
    "E001":{"name":"张三","department":"技术部","position":"高级工程师"},
    "E002":{"name":"李四","department":"财务部","position":"财务经理"},
    "E003":{"name":"无名","department":"市场部","position":"市场总监"},
    "E004":{"name":"王五","department":"实施部","position":"运维工程师"},
}


BUDGET_DB={
    "技术部":{"total":500000,"used":320000,"remaining":180000},
    "财务部":{"total":150000,"used":90000,"remaining":60000},
    "市场部":{"total":300000,"used":100000,"remaining":200000},
    "实施部":{"total":200000,"used":50000,"remaining":150000 },
}

@mcp.tool
async def query_employee(employee_id:str)->str:
    """
    查询员工基本信息
    :param employee_id: 员工编号, 例如 "E001"
    :return: 员工信息, 例如 {"name":"张三","department":"技术部","position":"高级工程师"}
    """

    employee = EMPLOYY_DB.get(employee_id)
    if employee is None:
        return f"未找到员工编号为{employee_id}的记录"
    else:
        return (
            f"员工信息:姓名{employee['name']},部门{employee['department']},职位{employee['position']}"
        )


@mcp.tool
async def query_department_budget(department_name:str)->str:
    """
    查询部门预算信息
    :param department_name: 部门名称, 例如 "技术部"
    :return: 预算信息, 例如 {"total":500000,"used":320000,"remaining":180000}
    """
    budget = BUDGET_DB.get(department_name)
    if budget is None:
        return f"未找到部门名称为{department_name}的记录"
    else:
        return (
            f"部门预算:总预算{budget['total']/10000}万,已用{budget['used']/10000}万,剩余{budget['remaining']/10000}万"
        )

# 启动服务器
if __name__ == '__main__':
    mcp.run(
        transport="http",
        host="0.0.0.0",
        port=18000,
    )