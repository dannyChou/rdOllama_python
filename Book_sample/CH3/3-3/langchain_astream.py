from langchain_ollama import OllamaLLM

# 初始化 LLM
llm = OllamaLLM(
    model="weitsung50110/llama-3-taiwan:8b-instruct-dpo-q4_K_M"
)

import asyncio

# astream() - 非同步串流請求
print("\n===== astream() - 非同步串流請求 =====")

async def async_stream():
    async for chunk in llm.astream("台灣的熱門程式語言有哪些？"):
        print(chunk, end="", flush=True)

asyncio.run(async_stream())
