import os
from dotenv import load_dotenv
from langchain.messages import SystemMessage, HumanMessage, AIMessage
from model_config import get_chat_model


def direct_main(message, agent):
    response = agent.invoke(message["messages"])
    return response.content


if __name__ == '__main__':
    load_dotenv()
    llm = get_chat_model()
    # Deprecated Tongyi initialization kept for reference:
    """
    llm = ChatTongyi(
        model="qwen-vl-plus",  # 注意所用模型
        api_key=os.getenv("DASHSCOPE_API_KEY")
    )
    """
    agent = llm
    message = {"messages": [HumanMessage("analyse the relationship between cancer and obesity")]}
    # message = {"messages": [HumanMessage("介绍一下三体这本书")]}
    response = direct_main(message, agent)
    print(response[0]['text'])
