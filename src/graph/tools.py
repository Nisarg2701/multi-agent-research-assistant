from enum import Enum

"""Setting this Up for step 5 so we can store multiple values in it as the tools will be fixed"""
class Tools(str, Enum):
    
    RAG = "rag"
    WEB = "web"