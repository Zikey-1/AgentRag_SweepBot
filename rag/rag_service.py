"""
总结服务类：用户提问，搜索参考资料，将提问和参考提交给模型，让模型总结回复
"""

import sys
import os
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from rag.vector_store import VectorStoreService
from utils.prompt_loader import load_rag_prompts
from langchain_core.prompts import PromptTemplate
from model.factory import chat_model

def check_api_key():
    if not os.environ.get('DASHSCOPE_API_KEY'):
        raise RuntimeError(
            "DASHSCOPE_API_KEY环境变量未设置。\n"
            "请在命令行中设置：set DASHSCOPE_API_KEY=your_api_key\n"
            "或者在系统环境变量中配置。"
        )

def print_prompt(prompt):
    print("="*20)
    print(prompt.to_string())
    print("="*20)
    return prompt

class RagSummarizeService(object):
    def __init__(self):
        self.vector_store = VectorStoreService()
        self.retriever = self.vector_store.get_retriever()
        self.prompt_text = load_rag_prompts()
        self.prompt_template = PromptTemplate.from_template(self.prompt_text)
        self.model = chat_model
        self.chain = self._init_chain()
    
    def _init_chain(self):
        chain = self.prompt_template | print_prompt | self.model | StrOutputParser()
        return chain
    
    def retriever_docs(self, query: str) -> list[Document]:
        return self.retriever.invoke(query)
    
    def rag_summarize(self, query: str) -> str:
        context_docs = self.retriever_docs(query)
        
        context_parts = []
        for i, doc in enumerate(context_docs, 1):
            context_parts.append(f"【参考资料{i}】：参考资料：{doc.page_content} | 参考元数据：{doc.metadata}\n\n")
        context = "".join(context_parts)
        
        try:
            return self.chain.invoke(
                {
                    "input": query,
                    "context": context,
                }
            )
        except Exception as e:
            # Check if this is related to missing API key or Dashscope issues
            error_str = str(e)
            if 'request' in error_str and 'KeyError' in error_str:
                raise RuntimeError(
                    "API请求失败。请检查DASHSCOPE_API_KEY环境变量是否正确设置。"
                    "\n设置方法：在命令行中执行 set DASHSCOPE_API_KEY=your_api_key"
                )
            raise


if __name__ == '__main__':
    check_api_key()
    rag = RagSummarizeService()
    print(rag.rag_summarize("小户型适合哪些扫地机器人"))
