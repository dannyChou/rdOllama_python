from langchain_ollama import OllamaLLM
from langchain_core.callbacks import BaseCallbackHandler

# 定義同步回呼處理器
class MySyncCallback(BaseCallbackHandler):
    def on_llm_start(self, serialized, query, **kwargs):
        print(f"LLM 啟動，使用的提問：{query}")

    def on_llm_end(self, response, **kwargs):
        print(f"LLM 回應完成，結果：{response}")

# 初始化 Ollama LLM，並添加回呼處理器
callback_handler = MySyncCallback()
llm = OllamaLLM(
    model="weitsung50110/llama-3-taiwan:8b-instruct-dpo-q4_K_M",
    callbacks=[callback_handler]
)

# 使用 stream 模式執行
for chunk in llm.stream("台灣的熱門程式語言有哪些？"):
    print(chunk, end="", flush=True)

