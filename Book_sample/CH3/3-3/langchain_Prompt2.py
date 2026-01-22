from langchain_core.prompts import ChatPromptTemplate

# 聊天提示模板（Chat Prompt Template）
chat_template = ChatPromptTemplate.from_messages([
    ("system", "你是一個智慧且友善的助手"),
    ("user", "請講一個與 {subject} 有關的笑話")
])

# 使用 invoke 方法，並傳入 subject 為 '狗狗'
response = chat_template.invoke({"subject": "狗狗"})
print(response) # [聊天提示模板] 輸出
