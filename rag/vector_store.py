import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_chroma import Chroma
from langchain_core.documents import Document
from utils.config_handler import chroma_conf
from model.factory import embed_model
from langchain_text_splitters import RecursiveCharacterTextSplitter
from utils.path_tool import get_abs_path
from utils.file_handler import pdf_loader, txt_loader,listdir_with_allowed_type,get_file_md5_hex
from utils.logger_handler import logger


class VectorStoreService:
    def __init__(self):
        self.vector_store = Chroma(
            collection_name=chroma_conf["collection_name"],
            embedding_function=embed_model,
            persist_directory=chroma_conf["persist_directory"],
        )
        
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chroma_conf["chunk_size"],
            chunk_overlap=chroma_conf["chunk_overlap"],
            separators=chroma_conf["separators"],
            length_function=len,
        )
    
    def get_retriever(self):
        return self.vector_store.as_retriever(search_kwargs={"k": chroma_conf["k"]})

    def load_document(self):


        md5_store_path = get_abs_path(chroma_conf["md5_hex_store"])
        processed_md5s = set()
        
        # 预先加载所有已处理的 MD5 到内存集合，优化校验速度 O(n) -> O(1)
        if not os.path.exists(md5_store_path):
            open(md5_store_path, "w", encoding="utf-8").close()
        else:
            with open(md5_store_path, "r", encoding="utf-8") as f:
                for line in f:
                    processed_md5s.add(line.strip())
            
        def save_md5_hex(md5_for_check: str):
            processed_md5s.add(md5_for_check)
            with open(md5_store_path, "a", encoding="utf-8") as f:
                f.write(md5_for_check + "\n")
            
        def get_file_documents(read_path: str):
            if read_path.endswith("txt"):
                return txt_loader(read_path)
                
            if read_path.endswith("pdf"):
                return pdf_loader(read_path)
                
            return []
    
        allow_files_path: list[str] = listdir_with_allowed_type(
            get_abs_path(chroma_conf["data_path"]),
            tuple(chroma_conf["allow_knowledge_file_type"]),
        ) 

        for path in allow_files_path:
            # 获取文件的MD5
            md5_hex = get_file_md5_hex(path)
                
            if md5_hex in processed_md5s:
                logger.info(f"[加载知识库]{path}内容已经存在知识库内，跳过")
                continue
                
            try:
                documents: list[Document] = get_file_documents(path)
                    
                if not documents:
                    logger.warning(f"[加载知识库]{path}内没有有效文本内容，跳过")
                    continue
                    
                split_document: list[Document] = self.splitter.split_documents(documents)
                    
                if not split_document:
                    logger.warning(f"[加载知识库]{path}分片后没有有效文本内容，跳过")
                    continue
                    
                # 将内容存入向量库
                self.vector_store.add_documents(split_document)
                    
                    # 记录这个已经处理好的文件的md5，避免下次重复加载
                save_md5_hex(md5_hex)
                    
                logger.info(f"[加载知识库]{path} 内容加载成功")
            except Exception as e:
                logger.error(f"[加载数据库]{path}加载失败: {str(e)}", exc_info=True)
                continue


if __name__ == '__main__':
    vs = VectorStoreService()
    vs.load_document()
    
    retriever = vs.get_retriever()
    
    res = retriever.invoke("迷路")
    for r in res:
        print(r.page_content)
        print("--"*20)