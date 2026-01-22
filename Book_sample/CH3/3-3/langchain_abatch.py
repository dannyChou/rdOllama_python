from langchain_ollama import OllamaLLM

# 初始化 LLM
llm = OllamaLLM(
    model="weitsung50110/llama-3-taiwan:8b-instruct-dpo-q4_K_M"
)

import asyncio

# abatch() - 非同步批量請求
print("\n===== abatch() - 非同步批量請求 =====")

async def async_batch():
    responses = await llm.abatch([
        "台灣的熱門程式語言有哪些？",
        "台灣的 AI 產業發展如何？",
        "台灣的開發者社群有哪些？"
    ])
    for i, res in enumerate(responses):
        print(f"問題 {i+1}：{res}")

asyncio.run(async_batch())
