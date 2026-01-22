from datetime import datetime

def get_datetime_info(location: str, show_time: bool) -> str:
    """根據地區與是否顯示時間，回傳今天的日期或時間"""
    now = datetime.now()
    if show_time:
        return f"{location}現在時間是 {now.strftime('%Y-%m-%d %H:%M:%S')}"
    else:
        return f"{location}今天日期是 {now.strftime('%Y-%m-%d')}"

from langchain_core.tools import StructuredTool

get_datetime_info_tool = StructuredTool.from_function(get_datetime_info)

print(get_datetime_info_tool.invoke({"location": "台北", 
                                     "show_time": True}))


