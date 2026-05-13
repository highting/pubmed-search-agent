import os
from langchain.messages import SystemMessage, HumanMessage, AIMessage
import ssl
import certifi
from dotenv import load_dotenv
import json
from pubmed_utils.pubmed_server import *
from functools import partial



def chat_without_model(message, llm):
    """
    用于与模型对话的函数

    Args:
        message (str): The message to send to the model
        llm: The language model instance
    """
    response = llm.invoke([HumanMessage(content=message)])
    
    # Robust decoding of response content
    content = response.content
    if isinstance(content, str):
        return content
    elif isinstance(content, list):
        text_parts = []
        for part in content:
            if isinstance(part, dict) and 'text' in part:
                text_parts.append(part['text'])
            elif isinstance(part, str):
                text_parts.append(part)
            else:
                text_parts.append(str(part))
        return "".join(text_parts)
    else:
        return str(content)
