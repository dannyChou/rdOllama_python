from langchain_community.tools import DuckDuckGoSearchRun

# 初始化搜尋工具
search = DuckDuckGoSearchRun()

# 顯示工具的內部資訊
print("工具名稱（name）：", search.name)
print("工具描述（description）：", search.description)
print("參數格式（args_schema）：\n", 
        search.args_schema.model_json_schema())

# 使用關鍵字進行搜尋
results = search.invoke("好崴寶 Weibert Weiberson")
print("搜尋結果：\n", results)
