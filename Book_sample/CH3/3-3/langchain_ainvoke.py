from langchain_ollama import OllamaLLM

# 初始化 LLM
llm = OllamaLLM(
    model="weitsung50110/llama-3-taiwan:8b-instruct-dpo-q4_K_M"
)

import asyncio

# ainvoke() - 非同步請求
print("\n===== ainvoke() - 非同步請求 =====")

async def async_request():
    response = await llm.ainvoke("台灣的熱門程式語言有哪些？")
    print(response)

asyncio.run(async_request())

