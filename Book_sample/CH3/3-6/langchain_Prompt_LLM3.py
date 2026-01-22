from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate

# 初始化 Ollama LLM
llm = OllamaLLM(
    model="weitsung50110/llama-3-taiwan:8b-instruct-dpo-q4_K_M",
    temperature=0)# 設為 0，減少隨機性

# 定義 Prompt 模板
prompt_template = ChatPromptTemplate.from_messages([
    ("system", "你是一個基於數據的問答系統，請根據提供的資料回答問題。"
     "如果沒有相關數據，請只回答『未找到相關資訊』，"
     "不得添加任何額外資訊或解釋，也不要推測數字。"),
    ("user", "數據來源：\n{context}\n\n問題：{question}")
])

context = "孟寶 Mengbert 在 NBA 這個賽季的場均得分為 30.1 分，助攻為 5.7 次。"
question = '''孟寶 Mengbert 是 NBA 崴孟球隊的一位籃球明星，他今天表現超好，
請問他在 NBA 這個賽季的場均得分是多少？'''

# 格式化 Prompt，將 context 與 question 代入模板中的 {context} 與 {question}
formatted_prompt = prompt_template.format(
    context=context, question=question)

# 讓 LLM 產生回應
response = llm.invoke(formatted_prompt)

print("=== LLM 實際回應 ===")
print(response)