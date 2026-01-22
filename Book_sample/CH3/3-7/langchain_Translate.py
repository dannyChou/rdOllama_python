from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.callbacks.streaming_stdout import (
    StreamingStdOutCallbackHandler
)

# Step 1: 設定 LLM 模型（不設置全局回呼管理器）
llm = OllamaLLM(
    model='weitsung50110/llama-3-taiwan:8b-instruct-dpo-q4_K_M'
)

# Step 2: 定義 Prompt 模版
prompt = ChatPromptTemplate.from_messages([
    ("system", 
     "你是一位多國語言翻譯助手，能夠將用戶提供的文字翻譯成"
     "多種語言。請根據用戶的要求，翻譯成指定的目標語言。"
     "輸出格式為：\n原文：\n目標語言：\n翻譯："),
    ("user", 
     "請將以下文字翻譯成{language}：{original}")
])

# Step 3: 在命令行中提示用戶輸入文字與目標語言
print("請輸入需要翻譯的文字：")
user_text = input()
print("\n請輸入目標語言 (例如：英文、日文、法文)：")
target_language = input()

# Step 4: 建立生成管道並執行，回呼設定在執行階段
print("-------------------------")
chain = prompt | llm
output = chain.invoke(
    {"original": user_text, "language": target_language},
    {"callbacks": [StreamingStdOutCallbackHandler()]}  # 執行時添加回呼
)
print("\n-------------------------")
