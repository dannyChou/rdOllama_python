from langchain_ollama import OllamaLLM
from langchain_core.callbacks.streaming_stdout import (
    StreamingStdOutCallbackHandler
)

# 初始化 LLM，並添加 StreamingStdOutCallbackHandler
llm = OllamaLLM(
    model='weitsung50110/llama-3-taiwan:8b-instruct-dpo-q4_K_M',
    callbacks=[StreamingStdOutCallbackHandler()]
)

# 使用 invoke()，但會透過回呼處理器即時輸出內容
print("\n===== invoke() - 串流輸出 =====")
llm.invoke("請介紹台灣的美食文化。")  # 內容將逐步顯示
