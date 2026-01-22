import asyncio
from langchain_ollama import OllamaLLM
from langchain_core.callbacks.base import AsyncCallbackHandler

# 定義非同步回呼處理器
class MyAsyncCallback(AsyncCallbackHandler):
    async def on_llm_start(self, serialized, query, **kwargs):
        print(f"（非同步）LLM 開始處理：{query}")

    async def on_llm_end(self, response, **kwargs):
        print(f"（非同步）LLM 處理完成，結果：{response}")

# 初始化 Ollama LLM，並添加回呼處理器
callback_handler = MyAsyncCallback()
llm = OllamaLLM(
    model="weitsung50110/llama-3-taiwan:8b-instruct-dpo-q4_K_M",
    callbacks=[callback_handler]
)

# 定義非同步函式，讓多個 LLM 任務並行執行
async def run_llm_task(prompt):
    async for chunk in llm.astream(prompt):
        print(chunk, end="", flush=True)

# 非同步執行多個 LLM 任務
async def main():
    tasks = [
        run_llm_task("請解釋人工智慧的基本概念。"),
        run_llm_task("機器學習和深度學習有什麼區別？"),
        run_llm_task("台灣的熱門程式語言有哪些？")
    ]
    
    await asyncio.gather(*tasks)  # 並行執行 LLM 任務

asyncio.run(main()) # 執行入口