import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain.agents import create_react_agent, AgentExecutor
from langchain_core.prompts import PromptTemplate
from model.factory import chat_model
from agent.tools.agent_tools import (rag_summarize, get_weather, get_user_location, get_user_id,
                                     get_current_month, fetch_external_data, fill_context_for_report)


class ReactAgent:
    def __init__(self):
        # 创建工具列表
        tools = [rag_summarize, get_weather, get_user_location, get_user_id,
                 get_current_month, fetch_external_data, fill_context_for_report]
        
        # ReAct 标准提示词模板（必须包含 tools, tool_names, agent_scratchpad）
        react_template = '''
你是一个智能助手，需要根据用户的问题决定是否调用工具。

可用工具：
{tools}

使用以下格式：

Question: 需要回答的问题
Thought: 你的思考过程
Action: 要执行的操作，应为 [{tool_names}] 之一
Action Input: 操作的输入参数
Observation: 操作结果
...（这个 Thought/Action/Action Input/Observation 可以重复 N 次）
Thought: 我现在知道最终答案了
Final Answer: 对原始输入问题的最终答案

开始！

Question: {input}
Thought:{agent_scratchpad}
'''
        
        # 创建提示词模板
        prompt = PromptTemplate.from_template(react_template)
        
        # 创建 agent
        agent = create_react_agent(
            llm=chat_model,
            tools=tools,
            prompt=prompt,
        )
        
        # 创建 executor，添加错误处理
        self.agent_executor = AgentExecutor(
            agent=agent, 
            tools=tools, 
            verbose=True,
            handle_parsing_errors=True
        )
    
    def execute_stream(self, query: str):
        for chunk in self.agent_executor.stream({"input": query}):
            if 'output' in chunk:
                yield chunk['output']


if __name__ == '__main__':
    agent = ReactAgent()
    
    for chunk in agent.execute_stream("给我生成使用报告"):
        print(chunk, end="", flush=True)
