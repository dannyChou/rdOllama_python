# 使用 ChatPromptTemplate 搭配 LLM 的範例
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate

# 初始化 Ollama LLM
llm = OllamaLLM(
    model='weitsung50110/llama-3-taiwan:8b-instruct-dpo-q4_K_M'
)

# 建立聊天提示模板
chat_template = ChatPromptTemplate.from_messages([
    ("system", "你是一個智慧且友善的助手"),
    ("user", "請給我講一個與 {subject} 有關的笑話")
])

# 將 subject 傳入提示模板並格式化後，傳給 LLM 執行推理
formatted_prompt = chat_template.invoke({"subject": "狗狗"})
result = llm.invoke(formatted_prompt)
print(result)
