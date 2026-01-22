from langchain_ollama import OllamaLLM

# 初始化 LLM
llm = OllamaLLM(
    model='weitsung50110/llama-3-taiwan:8b-instruct-dpo-q4_K_M'
)

from langchain_core.tracers.stdout import ConsoleCallbackHandler

handler = ConsoleCallbackHandler() # 建立回呼處理器

# 請求時添加回呼
result = llm.invoke("請用一句話形容蛋糕", 
                    {"callbacks": [handler]})
print(result)
