https://cloud.fynote.com/share/d/HzIbcRwz

HITL 的典型适用场景包括：

| 场景 | 说明 | 示例 |
| --- | --- | --- |
| **数据操作** | 涉及数据删除、修改的操作 | 批量删除用户记录、更新核心配置 |
| **资金交易** | 涉及金钱的操作 | 执行退款、发放优惠券、调整定价 |
| **对外通知** | 向外部发送消息 | 发送邮件、发布公告、发送短信 |
| **权限变更** | 涉及系统权限的操作 | 添加管理员、修改访问控制 |
| **需要人工输入** | 工具本身是占位符，需要真人回答 | 询问用户确认信息、征求用户意见 |


6.6. HITL生命周期
HITL 中间件的完整执行生命周期可以分为五个阶段：

1.模型调用：Agent调用LLM生成响应，模型返回的内容可能包含工具调用。
2.HumanInTheLoopMiddleware中间件拦截：该中间件中在after_model钩子中检查模型响应，如果存在需要审批的工具调用，则构建一个HITLRequest对象，其中包含操作列表（action_requests）和审批配置（review_configs）。
3.发出中断：调用interrupt()函数，Agent 执行暂停，当前图状态通过检查点持久化保存。
4.等待决策：Agent 进入等待状态，直到外部通过Command(resume=...)传入人工决策。
5.恢复执行：收到HITLResponse后，中间件根据决策类型执行不同操作：
    approve：原样执行工具调用。
    edit：使用修改后的参数执行工具调用。
    reject：不执行工具，合成一个带有反馈消息的ToolMessage返回给模型。
    respond：不执行工具，将人工回复直接作为ToolMessage返回给模型。

整个生命周期中，中间件从不需要关心"谁来审批"以及"审批流程怎么走"——只负责发出中断信号并处理结果。实际的审批流程（如通过 Web 界面、命令行工具）完全由外部系统实现，这与 LangChain Middleware 的解耦设计理念一脉相承


6.7. 自定义HITL
HumanInTheLoopMiddleware 的核心逻辑是"工具名匹配 → 触发中断"，它的审批条件是静态的，即：某个工具要么每次都中断，要么永远不中断。现实业务中，审批条件往往是动态的，如：数据操作工具exec_sql中，select查询放行，update/delete/drop操作中断，这种场景中静态的审批不再适合，这时候需要根据工具参数的值来动态决定是否审批时，就需要自定义 HITL。
自定义HITL中需要使用after_model中间件，因为该中间件运行在 LLM 输出工具调用之后、工具执行之前，这正是 HITL 拦截的正确位置，在该中间件中实现自定义HITL的逻辑，步骤如下：
1.从state中提取工具调用信息。after_model中间件中自带state参数，该参数中可以获取调用工具相关信息，以便判断是否需要进行中断。
2.编写动态审批条件。当获取到AIMessage中要调用需要人工介入的工具时，根据业务规则来判断是否需要中断。
3.调用interrupt()发出中断并处理返回值。interrupt() 是LangGraph 的原语，调用后图执行暂停，外部通过 Command(resume=...) 恢复。传入的参数格式决定恢复后拿到什么。例如：

```python

review_result = interrupt({
    "action_requests": [{
        "name": 工具名称,
        "args": 工具参数,
        "description": 工具中断描述,
    }],
    "review_configs": [{
        "action_name": 工具名称,
        "allowed_decisions": ["approve", "reject"],
    }],
})
# interrupt() 停在这里，等外部调用 Command(resume={...})
# 恢复后 review_result = {"decisions": [{"type": "approve"}]}

decision = review_result["decisions"][0]

```

### 4. 根据决策类型返回不同结果

在 after_model 中间件中根据不同的决策类型返回不同的值来控制工具是否执行。

| 决策类型 | 返回值 | 效果 |
| --- | --- | --- |
| **approve** | `return None` | 工具按原参数正常执行 |
| **reject** | `return {"messages": [ToolMessage(...)]}` | 工具不执行，合成一条反馈消息给模型 |
| **edit** | `return None` + 修改 `tool_call["args"]` | 工具以修改后的参数执行 |
| **respond** | `return {"messages": [ToolMessage(...)]}` | 工具不执行，人工回复作为工具结果 |






```shell

conda activate langchain_v1.2
pip install --upgrade "langchain==1.3.2" "langgraph==1.2.2" "langgraph-prebuilt==1.1.0"
pip install "langchain-core==1.4.0"


:: ============ 1. 激活环境 ============
conda activate langchain_v1.2

:: ============ 2. 备份 ============
pip freeze > C:\Users\Lenovo\backup_before_upgrade.txt
echo ✅ 已备份到 C:\Users\Lenovo\backup_before_upgrade.txt

:: ============ 3. 预演（dry-run）先看影响 ============
pip install --upgrade --dry-run "langchain==1.3.2" "langgraph==1.2.2" "langgraph-prebuilt==1.1.0"

:: ============ 4. 看完 dry-run 无降级，再执行 ============
pip install --upgrade "langchain==1.3.2" "langgraph==1.2.2" "langgraph-prebuilt==1.1.0"

:: ============ 5. 验证版本 ============
python -c "from importlib.metadata import version; [print(f'{p:28s}{version(p)}') for p in ['langchain','langchain-core','langgraph','langgraph-prebuilt']]"

:: ============ 6. 验证 version 参数 ============
python -c "from langgraph.pregel import Pregel; import inspect; print('version 支持:', 'version' in inspect.signature(Pregel.invoke).parameters)"



pip install "langchain-classic==1.0.1" "langchain-community==0.4.1" "langchain-text-splitters==1.1.0" "deepagents==0.4.12" "langchain-mcp-adapters==0.3.0"
pip install "mcp==1.28.1" "fastmcp==3.4.2" "fastmcp-slim==3.4.2"
pip install "langchain-anthropic==1.4.0" "anthropic==0.88.0" "langchain-google-genai==4.2.1" "google-genai==1.70.0" "langchain-ollama==1.0.1" "ollama==0.6.1"
pip install "dashscope==1.25.6" "tencentcloud-sdk-python==3.1.28" "python-docx==1.2.0" "lark==1.3.1"
pip install "langchain-mongodb==0.11.0" "langgraph-checkpoint-mongodb==0.3.1" "pymongo==4.15.5" "SQLAlchemy==2.0.45"
pip install "uvicorn==0.49.0" "starlette==1.3.1" "sse-starlette==3.4.5" "python-multipart==0.0.32" "pydantic-settings==2.12.0"

```

```shell
:: 1. 核心 import
python -c "from langchain.agents import create_agent; print('✅ create_agent')"
python -c "from langchain.agents.middleware import HumanInTheLoopMiddleware, SummarizationMiddleware; print('✅ middleware')"
python -c "from langgraph.pregel import Pregel; import inspect; print('version:', 'version' in inspect.signature(Pregel.invoke).parameters)"
python -c "from langgraph.checkpoint.mysql.pymysql import PyMySQLSaver; print('✅ MySQL saver')"
python -c "from langgraph.store.mysql import PyMySQLStore; print('✅ MySQL store')"

:: 2. 多模型
python -c "from langchain_deepseek import ChatDeepSeek; print('✅ deepseek')"
python -c "from langchain_openai import ChatOpenAI; print('✅ openai')"
python -c "from langchain_anthropic import ChatAnthropic; print('✅ anthropic')"

:: 3. MCP 生态
python -c "from mcp import ClientSession; print('✅ mcp')"
python -c "from fastmcp import FastMCP; print('✅ fastmcp')"

:: 4. 依赖健康
pip check
```





