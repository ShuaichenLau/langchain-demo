from fastmcp.server.auth.providers.jwt import RSAKeyPair

# 1.生成RSA密钥对
key_pair = RSAKeyPair.generate()

private_key = key_pair.private_key.get_secret_value() #私钥,用于签发token
public_key = key_pair.public_key #公钥 用于验证Token

# 2.用私钥签发 JWT Token （create_token方法内已包含私钥的使用）
jwt_token = key_pair.create_token(
    subject="agent-011",                # sub: Token 代表的主体（这里是 Agent 的 ID）
    issuer="my-company-auth-server",    # iss: 签发方标识，Server 会校验此值
    audience="internal-mcp-server",     # aud: 接收方标识，表明 Token 是专门给这个 MCP Server 用的
    expires_in_seconds=3600,            # exp: Token 1 小时后过期
)


# 3.输出结果
print("=" * 70)
print("公钥：后续复制到 mcp_server.py 的 PUBLIC_KEY 变量中")
print("=" * 70)
print(public_key)
print()
print("=" * 70)
print("JWT Token：后续复制到 mcp_client.py 的 JWT_TOKEN 变量中")
print("=" * 70)
print(jwt_token)
print()