from langchain_community.document_loaders import WebBaseLoader

# 載入單個網頁
loader = WebBaseLoader("https://www.youtube.com/@weibert/")
documents = loader.load()

# 列印單個網頁的內容
print("單個網頁內容:")
for doc in documents:
    print(doc.page_content)  # page_content 包含提取的文本

# 載入多個網頁
loader = WebBaseLoader([
    "https://www.youtube.com/@weibert/",
    "https://weitsung50110.github.io/"
])
documents = loader.load()

# 列印多個網頁的內容
print("\n多個網頁內容:")
for i, doc in enumerate(documents, start=1):
    print(f"網頁 {i}:")
    print(doc.page_content)  # page_content 包含提取的文本
    print("-" * 50)
