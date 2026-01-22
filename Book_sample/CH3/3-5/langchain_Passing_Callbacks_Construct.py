from langchain_ollama import OllamaLLM
from langchain_core.tracers.stdout import ConsoleCallbackHandler

handler = ConsoleCallbackHandler() # 建立回呼處理器

# 建構時就固定加入回呼
llm_with_callback = OllamaLLM(
    model='weitsung50110/llama-3-taiwan:8b-instruct-dpo-q4_K_M',
    callbacks=[handler]  
)

# 執行請求，自動觸發回呼
result = llm_with_callback.invoke("請用一句話形容日本櫻花")
print(result)
