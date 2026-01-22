from langchain_community.document_loaders import JSONLoader

# 初始化 JSONLoader，載入 JSON 檔案
loader = JSONLoader(
    file_path="json_weibert.json", # 指定 JSON 檔案路徑
    jq_schema=".[] | .content", # 只提取 "content" 欄位
    text_content=False, 
)

docs = loader.load()
print(docs[3])
print("\n")
print(docs[3].page_content)
print("\n")
print(docs[3].metadata)