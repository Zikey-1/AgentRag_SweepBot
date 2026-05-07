from typing import Callable, Any, Dict
from utils.prompt_loader import load_system_prompts, load_report_prompts
from typing import Dict, Any
from langchain_core.messages import ToolMessage
from utils.logger_handler import logger


def monitor_tool(func: Callable) -> Callable:
    """工具调用监控装饰器"""
    def wrapper(*args, **kwargs):
        # 获取工具名称和参数
        tool_name = func.__name__
        tool_args = kwargs if kwargs else args
        
        logger.info(f"[tool monitor]执行工具: {tool_name}")
        logger.info(f"[tool monitor]传入参数: {tool_args}")
        
        try:
            result = func(*args, **kwargs)
            logger.info(f"[tool monitor]工具{tool_name}调用成功")
            return result
        except Exception as e:
            logger.error(f"工具{tool_name}调用失败，原因: {str(e)}")
            raise e
    
    return wrapper


def log_before_model(state: Dict[str, Any]) -> None:
    """在模型执行前输出日志"""
    if 'messages' in state and state['messages']:
        logger.info(f"[log_before_model]即将调用模型，带有{len(state['messages'])}条消息。")
        latest_msg = state['messages'][-1]
        content_preview = getattr(latest_msg, 'content', str(latest_msg))[:100]
        logger.debug(f"[log_before_model]{type(latest_msg).__name__} | {content_preview}")


def report_prompt_switch(context: Dict[str, Any]) -> str:
    """动态切换提示词"""
    is_report = context.get("report", False)
    if is_report:
        return load_report_prompts()
    return load_system_prompts()
