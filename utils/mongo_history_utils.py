import os
import logging
from datetime import datetime
from unittest import result
from typing import Any
from pymongo import MongoClient,ASCENDING,DESCENDING
from bson import ObjectId
from dotenv import load_dotenv

load_dotenv()

class MongoHistoryTool:
    def __init__(self):
        """
        类初始化代码
        创建客户端，数据库，集合，索引
        """
        try:
            #创建客户端
            self.url = os.getenv("MONGO_URL", "mongodb://localhost:27017")
            self.client = MongoClient(self.url, serverSelectionTimeoutMS=2000)

            #获取数据库对象
            self.db_name = os.getenv("MONGO_DB", "knowledge_base")
            self.db = self.client[self.db_name]

            #获取会话记录的集合
            self.chat_message = self.db["chat_message"]

            #为会话记录集合创建索引
            self.chat_message.create_index([("session_id",1),("ts",-1)])

            # 记录成功日志，确认数据库连接和初始化完成
            logging.info(f"Successfully connected to MongoDB: {self.db_name}")

        except Exception as e:
            logging.error(f"Failed to connect to MongoDB: {e}")
            raise

_history_mongo_tool = MongoHistoryTool()
def get_history_mongo_tool()->MongoHistoryTool:
    """
    懒加载模式,为空时创建实例，不为空直接返回
    :return:
    """
    global _history_mongo_tool
    if _history_mongo_tool is None:
        _history_mongo_tool = MongoHistoryTool()

    return _history_mongo_tool

def clear_history(session_id:str) -> int:
    """
    清空该会话的的所有聊天记录
    :param session_id: 会话id
    :return: 实际删除的文档数量
    """
    mongo_tool = get_history_mongo_tool()
    try:
        #删除操作：删除所有session_id匹配的文档
        result = mongo_tool.chat_message.delete_many({"session_id":session_id})
        #打印日志
        logging.info(f"Deleted {result.deleted_count} messages for session {session_id}")
        #返回删除数量
        return result.deleted_count
    except Exception as e:
        logging.error(f"Error clearing history for session {session_id}: {e}")
        return 0

def save_chat_message(
    session_id: str,
    role: str,
    text: str,
    rewritten_query: str = "",
    item_names: list[str] = None,
    image_urls: list[str] = None,
    message_id: str = None
) ->str:
    """
    更新单条会话记录到MongoDB,支持新增消息，或者更新已有消息
    :param session_id: 会话唯一标识，关联对话所属的会话
    :param role: 消息角色，user（用户）/assistant（助手）
    :param text: 对话核心内容，用户的提问或助手的回答
    :param rewritten_query: 重写后的查询语句（可选，用于检索增强等场景，默认空字符串）
    :param item_names: 关联的商品名称列表（可选，支持多商品，默认None）
    :param image_urls: 关联的图片URL列表（可选，默认None）
    :param message_id: 记录主键ID（可选，有值则更新，无值则新增）
    :return: 插入/更新的记录唯一标识（新增返回ObjectId字符串，更新返回传入的message_id）
    """

    ts = datetime.now().timestamp()

    # 构造要插入/更新的文档数据（MongoDB的基本数据单元是文档，类似Python字典）
    document = {
        "session_id": session_id,  # 会话ID，关联维度
        "role": role,  # 消息角色
        "text": text,  # 消息内容
        "rewritten_query": rewritten_query or "",  # 问题优化后的改写，空值处理为空字符串
        "item_names": item_names,  # 关联商品名称列表
        "image_urls": image_urls,  # 关联图片URL列表
        "ts": ts  # 时间戳，排序和时间筛选维度
    }

    mongo_tool = get_history_mongo_tool()

    #有id则更新，没有则新增
    if message_id:
        result = mongo_tool.chat_message.update_one(
            {"_id": ObjectId(message_id)},
            {"$set": document}
        )
        return message_id
    else:
        result = mongo_tool.chat_message.insert_one(document)
        return str(result.inserted_id)

def update_message_item_names(ids: list[str], item_names: list[str]) -> int:
    """
    批量更新会话记录的商品标签
    :param ids: 会话的id
    :param item_names: 商品标签
    :return: 回填标签的数量
    """
    mongo_tool = get_history_mongo_tool()
    try:
        #将str转换为objectid
        object_ids = [ObjectId(id)for id in ids]
        #批量回填标签
        result = mongo_tool.chat_message.update_many(
            {"_id": {"$in": object_ids}},
            {"$set": {"item_names": item_names}}
        )
        #打印处理数量日志
        logging.info(f"Updated {result.modified_count} records to item_names: {item_names}")
        #返回处理数量
        return result.modified_count
    except Exception as e:
        logging.error(f"Error updating history item_names: {e}")
        return 0

def get_recent_messages(session_id: str, limit: int = 10) -> list[dict[str, Any]]:
    """
    取出历史对话，交给 LLM 做上下文。
    :param session_id:会话id
    :param limit:最大获取记录数量
    :return:聊天记录
    """
    mongo_tool = get_history_mongo_tool()

    try:
        #获取当前会话的聊天记录
        query = {"session_id": session_id}

        #先按时间倒序取最近的 limit 条，再反转回正序（旧->新）交给 LLM
        result = mongo_tool.chat_message.find(query).sort("ts", DESCENDING).limit(limit)

        #转换为列表
        messages = list(result)
        messages.reverse()

        return messages

    except Exception as e:
        logging.error(f"Error getting recent messages: {e}")

        return []

