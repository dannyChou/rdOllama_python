from langchain_ollama import OllamaLLM

# 初始化 LLM
llm = OllamaLLM(
    model="weitsung50110/llama-3-taiwan:8b-instruct-dpo-q4_K_M"
)

# batch() - 批量請求
print("\n===== batch() - 批量請求 =====")
prompts = [
    "請介紹台灣的熱門程式語言。",
    "機器學習和深度學習有什麼區別？",
    "人工智慧的應用有哪些？"
]

responses = llm.batch(prompts)
for i, res in enumerate(responses):
    print(f"問題 {i+1}：{res}")

