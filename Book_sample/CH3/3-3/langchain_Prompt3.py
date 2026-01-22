from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage

# 訊息佔位符提示模板（Messages Placeholder Prompt Template）
chat_template = ChatPromptTemplate.from_messages([
    ("system", "你是一個善於解答問題的助手"),
    MessagesPlaceholder("user_msgs")  # 用戶訊息佔位符
])

# 準備多則用戶訊息
user_messages = [
    HumanMessage(content="你好！"),
    HumanMessage(content="請問 Python 和 Java 有什麼不同？"),
    HumanMessage(content="如果要學 AI，推薦什麼語言？"),
    HumanMessage(content="感謝你的幫忙！")
]

# 傳入訊息列表給模板
response = chat_template.invoke({
    "user_msgs": user_messages
})

print(response) # [訊息佔位符提示模板] 輸出

