import sys
import os
import csv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from langchain_core.tools import tool
from rag.rag_service import RagSummarizeService
import random
from utils.config_handler import agent_conf
from utils.path_tool import get_abs_path
from utils .logger_handler import logger

rag = RagSummarizeService()

user_ids = ["1001", "1002", "1003", "1004", "1005", "1006", "1007", "1008", "1009", "1010"]
month_arr = ["2025-01", "2025-02", "2025-03", "2025-04", "2025-05", "2025-06", 
               "2025-07", "2025-08", "2025-09", "2025-10", "2025-11", "2025-12"]

external_data = {}

@tool(description="从向量存储中检索参考资料")
def rag_summarize(query: str) -> str:
    return rag.rag_summarize(query)

@tool(description="获取指定城市的天气，以消息字符串的形式返回")
def get_weather(city: str) -> str:
    return f"城市{city}天气为晴天，气温26摄氏度，空气湿度50%，南风1级，AQI21，最近6小时降雨概率极低"

@tool(description="获取用户所在城市的名称，以纯字符串形式返回")
def get_user_location() -> str:
    return random.choice(["深圳", "合肥", "杭州"])

@tool(description="获取用户的ID，以纯字符串形式返回")
def get_user_id() -> str:
    return random.choice(user_ids)

@tool(description="获取系统当前月份，格式为YYYY-MM")
def get_current_month() -> str:
    return random.choice(month_arr)

def generate_external_data():
    if not external_data:
        external_data_path = get_abs_path(agent_conf["external_data_path"])
        
        if not os.path.exists(external_data_path):
            raise FileNotFoundError(f"外部数据文件不存在：{external_data_path}")
        
        with open(external_data_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader)  # 跳过表头
            for row in reader:
                if len(row) >= 7:
                    user_id: str = row[0]
                    house_info: str = row[1]
                    family_type: str = row[2]
                    floor_material: str = row[3]
                    stats: str = row[4]
                    suggestion: str = row[5]
                    time: str = row[6]
                    
                    if user_id not in external_data:
                        external_data[user_id] = {}
                    
                    external_data[user_id][time] = {
                        "房屋信息": house_info,
                        "家庭类型": family_type,
                        "地板材质": floor_material,
                        "统计数据": stats,
                        "建议": suggestion,
                    }



@tool(description="获取指定用户在指定月份的扫地/扫描机器人使用记录，参数格式为 user_id,month（如 1001,2025-01），以纯字符串形式返回，如果未检索到则返回空字符串")
def fetch_external_data(params: str) -> str:
    generate_external_data()
    try:
        # 解析参数：格式为 user_id,month
        parts = params.split(',')
        if len(parts) >= 2:
            user_id = parts[0].strip()
            month = parts[1].strip()
            return external_data[user_id][month]
        else:
            logger.warning(f"[fetch_external_data]参数格式错误：{params}")
            return ""
    except KeyError:
        logger.warning(f"[fetch_external_data]未能检索到用户数据")
        return ""

@tool(description="调用后触发中间件自动为报告生成的场景动态注入上下文信息，为后续提示词切换提供上下文信息")
def fill_context_for_report():
    return "fill_context_for_report已调用"

# if __name__ == '__main__':
#     print(fetch_external_data.invoke({"user_id": "1001", "month": "2025-12"}))

