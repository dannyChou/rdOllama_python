from datetime import datetime
from langchain_core.tools import tool

# 使用 @tool 裝飾器快速建立工具，支援自動推斷屬性
@tool
def get_datetime_info(location: str, show_time: bool) -> str:
    """根據地區與是否顯示時間，回傳今天的日期或時間"""
    now = datetime.now()
    if show_time:
        return f"{location}現在時間是 {now.strftime('%Y-%m-%d %H:%M:%S')}"
    else:
        return f"{location}今天日期是 {now.strftime('%Y-%m-%d')}"

print(get_datetime_info.invoke({"location": "台北", "show_time": True}))

print("工具名稱（name）：", get_datetime_info.name)
print("工具描述（description）：", get_datetime_info.description)
print("工具參數格式（args_schema）：\n", 
    get_datetime_info.args_schema.model_json_schema())
