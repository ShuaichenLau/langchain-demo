https://cloud.fynote.com/share/d/jA0JAHWpQ#4-6-3--Summarize-Message-%E6%B6%88%E6%81%AF%E6%91%98%E8%A6%81_123

# SummarizationMiddleware会在模型调用后回复前进行总结，如果保留N条最新message，AI不会对最近这N条数据进行总结，只是对该N条之前的消息进行总结摘要。
# @after_model和@before_model中间件对应方法中最终可以返回None，表示不修改当前状态，继续执行后续流程。也可以返回“return {"messages": messages}”表示将messages内容追加到现有消息列表末尾，追加消息时会根据每个消息的id进行合并，即返回“return {"messages": messages}”也相当于什么都没有改变。

# 信息摘要是提炼重要内容，忽略次要信息，从而生成一个简短的、能反映原文主要意思的文本。
# 不等于上下文压缩


