from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_core.callbacks.streaming_stdout import (
    StreamingStdOutCallbackHandler)

# 初始化 Ollama 語言模型，啟用即時回饋
llm = OllamaLLM(
    model='weitsung50110/llama-3-taiwan:8b-instruct-dpo-q4_K_M',
    callbacks=[StreamingStdOutCallbackHandler()]
)

# 初始化 Ollama 嵌入模型
embedding_model = OllamaEmbeddings(
    model="weitsung50110/multilingual-e5-large-instruct:f16")


from langchain_community.vectorstores import FAISS

# 建立向量儲存並初始化檢索器
vector = FAISS.from_texts(['系統：你是一位 AI 助理，名字叫做孟孟'],
                          embedding_model)
retriever = vector.as_retriever()

from langchain_core.prompts import ChatPromptTemplate

# 提示模板：回答使用者問題
prompt_get_answer = ChatPromptTemplate.from_messages([
    ("system", "根據以下相關內容回答使用者的問題：\n\n{context}"),
    ("user", "{input}")])

retriever_chain = retriever  # 直接使用 retriever

from langchain.chains.combine_documents import (
    create_stuff_documents_chain)

# 建立檔案處理鏈
document_chain = create_stuff_documents_chain(
    llm, prompt_get_answer)

from langchain.chains import create_retrieval_chain

# 結合檢索器鏈和檔案處理鏈以建立檢索鏈
retrieval_chain_combine = create_retrieval_chain(
    retriever_chain, document_chain)

def main():
    while True:
        input_text = input('>>> ').strip() # 獲取使用者輸入

        if input_text.lower() == 'bye':
            print("再見！期待下次再與您對話！")
            break

        if input_text:
            # 處理輸入，並生成回應
            response = retrieval_chain_combine.invoke({
                'input': input_text,})

            # 將對話紀錄存入 FAISS，區分使用者與 AI 的發言
            vector.add_texts([
                f"使用者輸入：{input_text}",
                f"AI 回應：{response['answer']}"
            ])

            # LLM 輸出回應結構
            print("\n\n")
            print(response)

if __name__ == "__main__":
    main()
