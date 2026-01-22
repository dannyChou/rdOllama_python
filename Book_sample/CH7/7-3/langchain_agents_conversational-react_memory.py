from langchain_ollama import OllamaLLM

# 初始化 Ollama LLM
llm = OllamaLLM(
    model="weitsung50110/llama-3-taiwan:8b-instruct-dpo-q4_K_M"
)

from langchain_core.tools import tool 
import random
import string

# 工具: 密碼生成器
@tool(return_direct=True) # 工具回傳值直接做為最終回答
def generate_password(input: str) -> str:
    """生成一組隨機密碼，輸入密碼長度（預設為 12）。"""
    try:
        length = int(input) if input.isdigit() else 12
        characters = (
            string.ascii_letters + string.digits + string.punctuation)
        
        password = ''.join(random.choice(
            characters) for _ in range(length))
        return f"這是您需要的密碼：{password}。"
    except Exception as e:
        return f"密碼生成失敗：{e}。"

from langchain_community.document_loaders import WebBaseLoader

# 工具: 爬取網頁內容
@tool
def scrape_website(url: str) -> str:
    """抓取指定網址的網頁內容。"""
    try:
        print(f"嘗試抓取網址：{url}")
        loader = WebBaseLoader(url)
        docs = loader.load()
        content = " ".join([doc.page_content for doc in docs])
        # 回傳前 500 字作為網頁摘要
        return (
            f"以下是您要的網頁摘要內容（前500字）：\n\n{content[:500]}"
        )
    except Exception as e:
        print(f"抓取失敗，錯誤：{e}")
        return f"網頁抓取失敗：{e}。"

from langchain_community.tools import DuckDuckGoSearchRun

# 初始化搜尋引擎查詢工具
search_tool = DuckDuckGoSearchRun()

# 組成工具清單
tools = [
    generate_password,
    scrape_website,
    search_tool
]

from langchain_core.prompts import PromptTemplate

# 自定義 Prompt
custom_prompt = PromptTemplate(
    input_variables=["input", "chat_history"],
    template="""
你是一個智慧型 AI 助手，能回答問題並記住上下文。
當問題可以直接回答時，請直接回答。只有在必須使用工具時才使用它們。

以下是目前的對話記錄：
{chat_history}

使用者的最新問題是：{input}
請根據上下文回答問題，並僅在必要時使用工具。
"""
)

from langchain.memory import ConversationBufferMemory

# 初始化記憶體
memory = ConversationBufferMemory(
    memory_key="chat_history",  # 記憶的變數名
    return_messages=True        # 返回的記憶格式為訊息物件（Message objects）
)

from langchain.agents import initialize_agent

# 初始化代理
agent = initialize_agent(
    tools=tools,  # 工具列表
    llm=llm,  # 語言模型
    agent="conversational-react-description",  # 對話記憶代理
    verbose=True,  # 顯示執行細節
    agent_prompt=custom_prompt,  # 自訂 Prompt
    handle_parsing_errors=True,  # 處理解析錯誤
    memory=memory  # 對話記憶
)

# 主程式
def main():
    while True:
        user_query = input(">>> ") # 請輸入您想查詢的內容
        if user_query.lower() in ["bye", "exit", "quit"]:
            print("感謝您的使用，再見！")
            break

        response = agent.invoke({"input": user_query})
        print("\n")
        print(response) # LLM 輸出回應結構 - 記憶中的對話歷史

if __name__ == "__main__":
    main()
