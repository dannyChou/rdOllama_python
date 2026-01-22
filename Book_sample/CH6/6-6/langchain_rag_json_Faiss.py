from langchain_ollama import OllamaLLM
from langchain_core.callbacks.streaming_stdout import (
    StreamingStdOutCallbackHandler)

# 初始化 LLM
llm = OllamaLLM(
    model='weitsung50110/llama-3-taiwan:8b-instruct-dpo-q4_K_M',
    callbacks=[StreamingStdOutCallbackHandler()]
)

from langchain_community.document_loaders import JSONLoader

# JSON 檔案路徑
json_path = "json_weibert2.json"

# 使用 JSONLoader 提取完整的社交資訊（保留鍵和值）
loader = JSONLoader(
    file_path=json_path, 
    jq_schema=".[] | {name, username, email, social}",
    text_content=False  # 讓 page_content 保留 JSON 物件格式
)
docs = loader.load()

# 檢查 loader.load() 拆分後的頁面數
print(f"loader.load() 解析後，共有 {len(docs)} 頁")

# 顯示 loader.load() 拆分後的字數
for i, doc in enumerate(docs):
    num_chars = len(doc.page_content)
    print(f"頁面 {i+1}: {num_chars} 個字")

# 顯示loader.load() 拆分後，每個段落的內容
for i, doc in enumerate(docs):
    print(f"原始段落 {i+1}:\n{repr(doc.page_content)}\n{'-'*40}")
    
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

# 初始化嵌入模型
embeddings = OllamaEmbeddings(
    model='weitsung50110/multilingual-e5-large-instruct:f16'
)

# 建立向量資料庫
vectordb = FAISS.from_documents(docs, embeddings)
retriever = vectordb.as_retriever()

from langchain.chains.combine_documents import (
    create_stuff_documents_chain
)
from langchain.chains import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate

# 設置提示模板
prompt = ChatPromptTemplate.from_messages([
    ('system', '根據以下提供的上下文，使用中文回答用戶的問題：\n\n{context}'),
    ('user', '問題: {input}')
])

# 建立文件鏈與檢索鏈
document_chain = create_stuff_documents_chain(llm, prompt)
retrieval_chain = create_retrieval_chain(
    retriever, document_chain
)

# 主程式，處理用戶輸入與檢索
if __name__ == "__main__":
    print("歡迎使用崴寶資訊助手！輸入您的問題，輸入 'bye' 結束程式。")
    while True:
        user_query = input('>>> ')
        if user_query.lower() in ['bye', '退出', '結束']:
            print("感謝使用，再見！")
            break

        # 呼叫檢索鏈處理用戶問題，進行檢索與回答
        response = retrieval_chain.invoke({'input': user_query})
        
        # LLM 輸出回應結構
        print("\n\n")
        print(response)