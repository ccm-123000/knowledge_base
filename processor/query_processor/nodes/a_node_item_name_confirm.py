import json

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage


from config.llm_config import llm_config
from config.milvus_config import milvus_config
from processor.query_processor.base import NodeBase
from processor.query_processor.prompt.item_name_confirm import ITEM_NAME_EXTRACT_TEMPLATE, \
    ITEM_NAME_EXTRACT_SYSTEM_PROMPT
from processor.query_processor.state import QueryGraphState
from tool.logger import logger
from utils.embedding_utils import generate_embeddings
from utils.milvus_utils import get_milvus_client, create_hybrid_search_requests, hybrid_search
from utils.mongo_history_utils import get_recent_messages, save_chat_message, update_message_item_names


class NodeItemNameConfirm(NodeBase):
    """
    节点功能：确认用户问题中的核心商品名称。
    """

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_item_name_confirm"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        :param state: 工作流状态对象
        :return: 更新后的状态对象
        """
        logger.info(f"【{self.name}】正在运行")

        #1.校验数据
        session_id,original_query = self._step_1_validate_param(state)

        #2.获取历史会话
        history = get_recent_messages(session_id)
        logger.info(f"步骤2：获取到 {len(history)} 条历史消息")
        # 更新状态
        state["history"] = history

        #3.保存用户原始问题
        message_id = save_chat_message(session_id, "user", original_query)
        logger.info(f"步骤3：用户消息已初始保存, ID: {message_id}")

        #4.获取商品标签，并重构问题
        extract_res = self._step_4_extract_info(history,original_query)
        item_names = extract_res.get("item_names")
        rewritten_query = extract_res.get("rewritten_query")
        #更新状态
        state["rewritten_query"] = rewritten_query
        state["item_names"] = item_names


        # 商品名对齐结果，未提取到商品名时为空结果
        align_result = {"confirmed_item_names": [], "options": []}

        if len(item_names) > 0:
            # 5.向量库查找商品
            query_results = self._step_5_vectorize_and_query(item_names)
            # 6.对商品进行评分
            align_result = self._step_6_align_item_names(query_results)
        else:
            logger.info("Node: 未提取到商品名，跳过向量检索")


        #7.查找商品，并返回结果
        state = self._step_7_check_confirmation(state, align_result, history)

        #8.写入历史会话
        self._step_8_write_history(state, session_id, rewritten_query, message_id)
        return state

    def _step_1_validate_param(self, state: QueryGraphState) -> tuple[str, str]:

        session_id = state.get("session_id")
        if not session_id:
            raise ValueError("核心参数session_id缺失")

        original_query = state.get("original_query")
        if not original_query:
            raise ValueError("核心参数original_query缺失")

        return session_id, original_query

    def _step_4_extract_info(self, history, query):
        """
        使用llm模型通过历史记录查找相应的商品，没有该商品返回空列表，并且重新整改原始问题
        :param history: 上下文记录
        :param original_query: 原始问题
        :return: 返回字典
        {
            item_names:["商品1","商品2",...],
            rewritten_query:"llm重新整改的独立问题"
        }
        """
        try:
            #1.获取llm
            chat_model = ChatOpenAI(
                model=llm_config.item_model,
                api_key=llm_config.api_key,
                base_url=llm_config.base_url,
                temperature=llm_config.llm_temperature,
                # 开启JSON标准输出模式，强制模型返回可解析的json_object
                model_kwargs={
                    "response_format": {"type": "json_object"}
                }
            )

            # 2. 构造历史对话文本，拼接为"角色: 内容"的格式，供LLM做上下文理解
            history_text = ""
            for msg in history:
                role = msg.get("role")
                content = msg.get("text")
                history_text += f"{role}: {content}\n"

            # 3. 处理和动态拼接提示词
            # 为了把大括号当作 “普通字符” 保留下来，用双大括号 {{ 表示普通的左大括号 {，双大括号 }} 表示普通的右大括号 }。
            user_prompt = ITEM_NAME_EXTRACT_TEMPLATE.format(
                history_text=history_text,
                query=query
            )

            # 4. 构造LLM调用的消息列表，包含系统角色（定义助手身份）和用户角色（传入提示词）
            messages = [
                SystemMessage(content=ITEM_NAME_EXTRACT_SYSTEM_PROMPT),
                HumanMessage(content=user_prompt)
            ]

            # 5. 调用LLM客户端，发起请求获取结果
            response = chat_model.invoke(messages)
            content = response.content

            # 6. 数据清洗：处理LLM可能返回的代码块格式（如```json ... ```），去除包裹符
            if content.startswith("```json"):
                content = content.replace("```json", "").replace("```", "")

            # 7. 数据解析：将JSON字符串转为字典
            result = json.loads(content)

            #8.字段兜底
            if "item_names" not in result:
                result["item_names"] = []
            if "rewritten_query" not in result:
                result["rewritten_query"] = query

            # 9. 给item_names 去除空格，防止后续向量检索时因为多余空格导致匹配失败。
            result["item_names"] = [
                name.replace(" ", "").replace("\n", "").replace("\t", "").replace("\r", "")
                for name in result["item_names"]
            ]

            return result

        except Exception as e:
            logger.error(f"大模型调用异常：{e}")
            # 异常时返回默认结果：空商品名列表+原始查询
            return {"item_names": [], "rewritten_query": query}

    def _step_5_vectorize_and_query(self,item_names):
        """
        BGEM3 稠密 + 稀疏混合向量检索，去Milvus集合（商品名向量库）做模糊匹配
        :param query_results:
        :return:匹配的商品和向量维度
        """

        results = []

        #1.获取Minvus客户端
        client = get_milvus_client()
        if not client:
            logger.error("连接 Milvus 失败")
            return results

        # 2、从环境变量中获取Milvus中存储商品名称向量的集合名（表名）
        collection_name = milvus_config.item_name_collection

        #3.为参数生成稠密向量和稀疏向量
        embeddings = generate_embeddings(item_names)

        for i in range(len(item_names)):
            try:
                dense_vector = embeddings.get("dense")[i]
                sparse_vector = embeddings.get("sparse")[i]

                reqs = create_hybrid_search_requests(
                    dense_vector=dense_vector,
                    sparse_vector=sparse_vector,
                    limit=5
                )#取出两种向量最相似的五条

                search_res = hybrid_search(
                    client=client,  # Milvus客户端连接实例
                    collection_name=collection_name,  # 目标向量集合名（存储商品向量的表）
                    reqs=reqs,  # 混合搜索请求对象列表
                    ranker_weights=(0.8, 0.2),  # 稠/稀疏向量评分权重配比（和为1最佳）
                    limit=5,  # 最终返回Top5匹配结果
                    norm_score=True,  # 开启评分归一化，统一评分量级为0-1
                    output_fields=["item_name"]  # 指定返回Milvus中存储的商品名字段（业务字段）
                )

                #商品保存结果
                matches = []
                #检索是否生效
                if search_res and len(search_res) > 0:
                    for hit in search_res[0]:
                        # 提取匹配结果中的商品名和评分，做防KeyError处理（设置默认空字典）
                        # hit格式：{"id": 数据库ID, "distance": 相似度评分, "entity": {"item_name": "标准化商品名"}}
                        matches.append(
                            {
                                "item_name": hit.get("entity", {}).get("item_name"),  # 数据库标准化商品名
                                "score": hit.get("distance"),  # 0-1相似度评分
                            }
                        )
                        # 将当前商品名的原始名称+匹配结果，封装后加入最终结果列表
                results.append({
                    "extracted_name": item_names[i],  # step4提取的原始商品名称
                    "matches": matches  # 该商品名的Top5匹配结果（含评分）
                })

            except Exception as e:
                logger.error(f"查询商品名 '{item_names[i]}' 时出错: {e}")

        return results

    def _step_6_align_item_names(self,query_results):
        """
        根据评分进行分类
        超过0.85视为就是该名称
        不超过0.85,超过0.6则视为候选
        都没有0.6则返回空
        :return:商品名对齐结果，包含确认列表和候选列表
        """

        # 1、初始化确认商品名列表（符合高置信度规则的商品名）
        confirmed_item_names: list[str] = []
        # 2、初始化候选商品名列表（低置信度，需用户确认的商品名）
        options: list[str] = []

        logger.info(f"步骤6：获得待处理的数据源：{query_results}")

        for res in query_results:
            # 提取原始的数据，商品名和匹配结果
            extracted_name = (res.get("extracted_name", "") or "").strip()
            # 获取匹配的商品名，无就获取空列表
            matches = res.get("matches", []) or []
            # 若无匹配结果，直接跳过当前商品名的对齐
            if not matches:
                continue

            high = [m for m in matches if m.get("score", 0) > 0.85]
            mid = [m for m in matches if m.get("score", 0) >= 0.6]

            #评分高于0.85的都可以直接确认
            if len(high) > 0:
                for m in high:
                    confirmed_item_names.append(m.get("item_name"))
                continue

            if len(mid) > 0:
                # 取中置信度结果的前5个，加入候选列表
                for m in mid[:3]:
                    options.append(m.get("item_name"))

        return {
            "confirmed_item_names": list(set(confirmed_item_names)),  # 去重，避免重复确认
            "options": list(set(options))  # 去重，避免重复候选
        }

    def _step_7_check_confirmation(self, state,align_result, history):
        """
        根据分数来更新三种状态
        1.有确认商品
        2.有候选商品
        3.没有商品
        :param state:状态
        :param align_result:分数结果
        :param history: 历史会话
        :return:
        """

        # 从对齐结果中提取确认商品名列表，无则空列表
        confirmed = align_result.get("confirmed_item_names", [])
        # 从对齐结果中提取候选商品名列表，无则空列表
        options = align_result.get("options", [])

        if confirmed:
            # 收集历史消息中未关联商品名的消息ID（需批量更新关联）
            ids_to_update = []
            for msg in history:
                if not msg.get("item_names"):  # 仅更新item_names为空的历史消息
                    mid = msg.get("_id")  # 提取消息唯一ID
                    if mid:
                        ids_to_update.append(str(mid))  # 转为字符串，避免ID格式问题

            if ids_to_update:
                update_message_item_names(ids_to_update, confirmed)

            # 更新会话状态
            state["item_names"] = confirmed
            state["answer"] = ""

            return state

        if options:

            options_str = "、".join(options)
            # 构造向用户确认的提示语
            answer = f"您是想问以下哪个产品：{options_str}？请明确一下型号。"
            # 更新会话状态
            state["answer"] = answer
            state["item_names"] = []
            return state

            # 分支C：无确认商品名，且无候选商品名（无匹配结果，需用户重新提供）
        state["answer"] = "抱歉，未找到相关产品，请提供准确型号以便我为您查询。"
        state["item_names"] = []
        return state

    def _step_8_write_history(self, state, session_id, rewritten_query, message_id):
        """
         8 把本次处理的核心信息（用户问题、助手答案、商品名、改写查询）写入MongoDB的会话历史
         包含2个核心操作：1. 写入助手答案（若有）；2. 更新用户原始问题的关联信息
         :param state: 字典 - step6更新后的会话状态，包含answer/item_names等字段
         :param session_id: 字符串 - 会话唯一标识
         :param rewritten_query: 字符串 - step3改写后的完整问题
         :param message_id: 字符串 - 本次用户问题的消息唯一ID
         :return:
         """
        # 若会话状态中有助手答案（分支B/C），写入助手消息到历史
        if state.get("answer"):
            save_chat_message(
                session_id=session_id,  # 会话ID，关联所属会话
                role="assistant",  # 消息角色：助手
                text=state["answer"],  # 消息内容：向用户确认的提示语/无结果提示语
                rewritten_query="",  # 助手消息无需改写查询，设为空
                item_names=state.get("item_names", [])  # 关联的商品名列表（分支B/C均为空）
            )

        # 强制更新本次用户原始问题的关联信息（核心：补充改写查询、商品名）
        save_chat_message(
            session_id=session_id,  # 会话ID，关联所属会话
            role="user",  # 消息角色：用户
            text=state["original_query"],  # 消息内容：用户原始查询
            rewritten_query=rewritten_query,  # 补充step3改写后的完整问题
            item_names=state.get("item_names", []),  # 补充关联的商品名列表
            message_id=message_id  # 消息ID，指定更新已存在的用户消息（而非新增）
        )


        return state


if __name__ == "__main__":

    # 初始化图状态
    init_state = {
        "original_query": "怎么调他的转印温度？"
    }

    # 创建节点对象
    node_item_name_confirm = NodeItemNameConfirm()
    # 执行节点的单元测试
    result = node_item_name_confirm(init_state)
    # 将返回的图状态进行json序列化
    json_state = json.dumps(result, ensure_ascii=False, indent=4)
    # 输出
    logger.info(json_state)