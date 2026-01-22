from langchain_ollama import OllamaLLM
from langchain_core.callbacks.streaming_stdout import (
    StreamingStdOutCallbackHandler)

# 初始化 LLM
llm = OllamaLLM(
    model='weitsung50110/llama-3-taiwan:8b-instruct-dpo-q4_K_M',
    callbacks=[StreamingStdOutCallbackHandler()]
)

from langchain_community.document_loaders import PyPDFLoader

# 載入並分割 PDF 文件
pdf_path = "pdf_weibert2.pdf"
loader = PyPDFLoader(pdf_path)
docs = loader.load()

# 顯示 loader.load() 拆分後的頁面數
print(f"loader.load() 解析後，共有 {len(docs)} 頁")

# 顯示 loader.load() 拆分後的字數
for i, doc in enumerate(docs):
    num_chars = len(doc.page_content)
    print(f"頁面 {i+1}: {num_chars} 個字")

# 顯示loader.load() 拆分後，每個段落的內容
for i, doc in enumerate(docs):
    print(f"原始段落 {i+1}:\n{repr(doc.page_content)}\n{'-'*40}")

from langchain_text_splitters.character import (
    RecursiveCharacterTextSplitter)

# 文本分割器設置
chunk_size = 320  # 每段文字的長度
chunk_overlap = 80  # 重疊部分

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=chunk_size, chunk_overlap=chunk_overlap,
    separators=["\n\n", "。 ", " "]  # 先按段落拆分，再按句子，最後按單詞
)

# 將原始文件分割成小塊
split_docs = text_splitter.split_documents(docs)
print(f"總共拆分了 {len(split_docs)} 個 chunk")

# 顯示拆分後的 chunk 內容
for idx, chunk in enumerate(split_docs):
    print(f"Chunk {idx+1}:\n{repr(chunk.page_content)}\n{'-'*40}")
    
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

# 初始化嵌入模型
embeddings = OllamaEmbeddings(
    model='weitsung50110/multilingual-e5-large-instruct:f16'
)

# 建立向量資料庫
vectordb = FAISS.from_documents(split_docs, embeddings)
retriever = vectordb.as_retriever()

from langchain.chains.combine_documents import (
    create_stuff_documents_chain
)
from langchain.chains import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate

# 設置提示模板
prompt = ChatPromptTemplate.from_messages([
    ('system', '根據以下提供的內容，使用中文回答用戶的問題：\n\n{context}'),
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

        # 呼叫 retrieval_chain 處理用戶問題，進行檢索與回答
        response = retrieval_chain.invoke({'input': user_query})

        # LLM 輸出回應結構
        print("\n\n")
        print(response)
