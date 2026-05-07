"""
为整个工程提供统一的绝对路径工具
"""
import os

def get_project_root():
    """
    获取工程所在的根目录
    """
    current_file = os.path.abspath(__file__)
    # 获取工程的根目录，utils 的父目录就是项目根目录
    project_root = os.path.dirname(os.path.dirname(current_file))
    return project_root

def get_abs_path(relative_path: str) -> str:
    """
    获取相对路径的绝对路径
    """
    project_root = get_project_root() 
    return os.path.join(project_root, relative_path)

if __name__ == "__main__":
    print(get_abs_path("config/config.txt"))

    
