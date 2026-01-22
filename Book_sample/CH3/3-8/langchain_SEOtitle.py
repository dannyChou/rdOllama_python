from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate

# Step 1: 設定 LLM 模型
llm = OllamaLLM(
    model='weitsung50110/llama-3-taiwan:8b-instruct-dpo-q4_K_M'
)

# Step 2: 定義 Prompt 模版
prompt = ChatPromptTemplate.from_messages([
    ("system",
     "你是一位專業的文案寫手，擅長撰寫引人入勝的文章標題，"
     "並熟悉 SEO 技術。你的任務是根據用戶提供的文章內容，"
     "生成一個吸引人的 SEO 標題。\n輸出格式為：\nSEO 標題："),
    ("user",
     "請根據以下文章內容生成一個 SEO 標題："
     "文章內容-{article}")
])

# Step 3: 在命令行中提示用戶輸入文章內容
print("請輸入文章內容：")
user_article = input()

# Step 4: 建立生成管道並
chain = prompt | llm

# Step 5: 使用 .stream() 實現流式輸出
print("-------------------------")
print("生成的 SEO 標題：")
for chunk in chain.stream({"article": user_article}):  # 逐塊輸出
    print(chunk, end="", flush=True)  # 即時顯示
print("\n-------------------------")
