
from unittest.mock import MagicMock

from practice.langgraph_llm import invoke_sqlite_session

mock_client = MagicMock()

response = MagicMock()
response.choices[0].message.content = "收到"
response.choices[0].message.tool_calls = None

mock_client.chat.completions.create.return_value = response

# 使用固定的数据库文件路径和 thread_id
db_path = "agent_restart_demo.sqlite"
thread_id = "restart-001"

# TODO 1：
# 使用 input() 获取本轮用户输入
user_text = input("请输入消息：")

# TODO 2：
# 调用 invoke_sqlite_session()
messages = invoke_sqlite_session(client=mock_client,db_path=db_path,thread_id=thread_id,user_text=user_text)

print("当前会话消息总数：", len(messages))

# TODO 3：
# 遍历 messages
# 打印每条消息的 content
for message in messages:
    print(message.content)