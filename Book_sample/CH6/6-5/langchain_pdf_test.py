from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("pdf_weibert.pdf")

docs = loader.load()
print(docs)
