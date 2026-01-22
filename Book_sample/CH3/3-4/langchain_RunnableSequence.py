from langchain_core.runnables import RunnableLambda
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM

# 初始化 LLM
llm = OllamaLLM(
    model='weitsung50110/llama-3-taiwan:8b-instruct-dpo-q4_K_M'
)

# 預處理函式：加提示詞
preprocess = RunnableLambda(lambda x: f"關鍵字：{x}")

# Prompt 模板：控制輸出格式
prompt = PromptTemplate.from_template("請生成簡短的句子(20字以內)：{text}")

# 後處理函式：加上標籤
postprocess = RunnableLambda(lambda x: f"[生成結果] {x}")

# ===== 方法 1：使用 | 運算子串接流程 =====
sequence = preprocess | prompt | llm | postprocess

# 單一輸入
result = sequence.invoke("蛋糕")
print(result) # RunnableSequence 單一輸入結果

# 批量輸入
batch_result = sequence.batch([
    "美麗的蓮花", 
    "日本", 
    "孟寶的感情小教室"
])

for r in batch_result:
    print(r) # RunnableSequence 批量輸入結果

# ===== 方法 2：分步執行，手動傳遞 =====
output1 = preprocess.invoke("甜點")  # 預處理
prompt_filled = prompt.invoke({"text": output1})  # 套用 Prompt 模板
llm_output = llm.invoke(prompt_filled)  # LLM 推論
final_output = postprocess.invoke(llm_output)  # 後處理

print(final_output) # 分步執行，單一輸入結果

# ===== 方法 3：使用 .pipe() 方法串接 =====
chain_pipe = preprocess.pipe(prompt).pipe(llm).pipe(postprocess)
pipe_result = chain_pipe.invoke("程式設計")
print(pipe_result) # Pipe 方法，單一輸入結果

# .pipe() 也可串接一般函式，無需包裝成 Runnable
chain_pipe_simple = preprocess.pipe(
    prompt).pipe(llm).pipe(lambda x: f"[Pipe結果] {x}")
    
pipe_result_simple = chain_pipe_simple.invoke("學日文")
print(pipe_result_simple) # 直接傳入一般函式，Pipe 方法結果

# | 運算子同樣支援串接一般函式
sequence_simple = preprocess | prompt | llm | (
    lambda x: f"[串接一般函式結果] {x}")
    
result_simple = sequence_simple.invoke("旅遊")
print(result_simple) # 直接將一般函式與 RunnableLambda 串接結果
