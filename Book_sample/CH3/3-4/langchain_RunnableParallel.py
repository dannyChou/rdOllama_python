from langchain_ollama import OllamaLLM

# 初始化 LLM
llm = OllamaLLM(
    model='weitsung50110/llama-3-taiwan:8b-instruct-dpo-q4_K_M'
)

from langchain_core.runnables import (
    RunnableLambda, RunnableParallel)
from langchain_core.prompts import PromptTemplate

# 預處理：加上提示詞
preprocess = RunnableLambda(lambda x: f"關鍵字：{x}")

# Prompt 1：簡短句子
prompt_short = PromptTemplate.from_template(
    "請生成簡短的句子(20字以內)：{text}")
chain_short = prompt_short | llm | (lambda x: f"[簡短句子] {x}")

# Prompt 2：講笑話
prompt_joke = PromptTemplate.from_template(
    "請針對{text}講一個簡短的笑話(20字以內)")
chain_joke = prompt_joke | llm | (lambda x: f"[笑話] {x}")

# ===== 建立 RunnableParallel 流程（2條任務）=====
parallel_chain = preprocess | RunnableParallel(
    Sentence=chain_short,
    Joke=chain_joke
)

# 單一輸入測試
parallel_result = parallel_chain.invoke("蛋糕")
print(parallel_result) # RunnableParallel 單一輸入結果

# 批量輸入測試
batch_result = parallel_chain.batch([
    "美麗的蓮花", 
    "日本", 
    "孟寶的感情小教室"
])

for res in batch_result:
    print(res) # RunnableParallel 批量輸入結果
