from langchain_openai import ChatOpenAI

from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import StateFieldError
from processor.import_processor.state import ImportGraphState
import logging
from config import llm_config, milvus_config
from processor.query_processor.prompt.item_name_recognition import ITEM_NAME_USER_PROMPT_TEMPLATE, \
    ITEM_NAME_SYSTEM_PROMPT
from langchain_core.messages import SystemMessage, HumanMessage
from config.milvus_config import milvus_config
from utils import milvus_utils
from utils.embedding_utils import generate_embeddings
from utils.milvus_utils import escape_milvus_string
from pymilvus import DataType



class NodeItemNameRecognition(BaseNode):
    """
    主体识别节点：主体识别与标签提取
    """

    name = "node_item_name_recognition"

    def process(self, state: ImportGraphState):
        """
        LangGraph 核心节点：商品主体名称识别
        流程总览：
            1. 提取输入
            2. 构建大模型上下文
            3. 调用大模型识别商品名称
            4. 回填商品名称到状态和切片
            5. 生成商品名称的稠密/稀疏向量
            6. 将数据存入Milvus向量数据库

        必要参数：task_id、file_title, chunks
        更新参数：item_name

        :param state: 工作流状态对象
        :return: 更新后的状态对象
        """
        logging.info(f"{self.name}正在执行")

        #1.提取校验
        file_title,chunk=self._step_1_get_inputs(state)

        #2.拼接文本，构造上下文
        context=self._step_2_build_context(chunk)

        #3.调用大模型，生成标签
        item_name=self._step_3_call_llm(file_title, context)

        #4.回填标签到切片和状态
        state = self._step_4_update_chunks(state, chunk, item_name)

        #5.生成稠密向量和稀疏向量
        dense_vector, sparse_vector = self._step_5_generate_vectors(item_name)

        #6.将数据存入Milvus向量数据库
        self._step_6_save_to_milvus(state, file_title, item_name, dense_vector, sparse_vector)

        # 打印识别结果
        self.logger.info(f"--- 识别完成: {item_name} ---")
        return state

    def _step_1_get_inputs(self, state: ImportGraphState)-> tuple[str, list[dict]]:
        # 1、参数校验
        file_title = state.get("file_title")
        if not file_title:
            raise StateFieldError(field_name="file_title", message="文件标题不能为空", expected_type=str)

        chunks = state.get("chunks")
        if not chunks:
            raise StateFieldError(field_name="chunks", message="chunks不能为空", expected_type=list)

        if not isinstance(chunks, list):
            raise StateFieldError(field_name="chunks", message="chunks数据类型不正确", expected_type=list)

        return file_title, chunks

    def _step_2_build_context(self, chunks: list[dict]) -> str:
        """
        核心作用：
            1. 限制切片数量：仅取前k个切片，避免上下文过长
            2. 限制字符长度：总上下文字符限制，适配大模型输入上限
            3. 格式化内容：带序号的结构化格式，提升大模型识别精度
        :param chunks: 文本切片列表
        :return: 格式化后的上下文字符串
        """

        parts:list[str] = []
        total_char=0
        for idx,chunk in enumerate(chunks[:self.config.item_name_chunk_k],start=1):

            chunk_title=(chunk.get("title") or "").strip()
            chunk_content=(chunk.get("content") or "").strip()

            #切片格式
            piece=f"【切片{idx}】\n标题{chunk_title}\n内容：{chunk_content}"
            parts.append(piece)

            #记录最大字符数，以免太多
            total_char+=len(piece)

            #判断是否还能切分
            if total_char>self.config.item_name_chunk_size:
                self.logger.warning(f"累计字符数{total_char}已超过限制{self.config.item_name_chunk_size}，停止切分")
                break

        context="\n\n".join(parts).strip()

        #对返回结果进行二次判断
        final_context = context[:self.config.item_name_chunk_size]

        return final_context

    def _step_3_call_llm(self, file_title: str, context: str) -> str:
        """
        核心逻辑：
            1. 上下文为空 → 直接返回file_title（兜底，无需调用大模型）
            2. 上下文非空 → 加载标准化prompt模板，构建大模型对话消息
            3. 调用大模型后对返回结果做清洗，过滤无效字符
            4. 大模型返回空/调用异常 → 均返回file_title兜底，保证流程不中断
        核心特性：
            - 提示词解耦：通过load_prompt加载本地模板，无需硬编码
            - 格式兼容：兼容不同LLM客户端返回格式，防止属性报错
            - 异常兜底：全异常捕获，大模型服务不可用时不影响主流程
        :param file_title: 处理后的文件标题
        :param context: 步骤2构建的结构化切片上下文
        :return: 清洗后的商品名称
        """
        #检查上下文是否为空
        if not context:
            return file_title

        try:
            #加载提示词模板
            user_prompt = ITEM_NAME_USER_PROMPT_TEMPLATE.format(
                file_title=file_title, context=context
            )
            #初始化llm
            llm = ChatOpenAI(
                model=llm_config.llm_model,
                api_key=llm_config.api_key,
                base_url=llm_config.base_url,
                temperature=llm_config.llm_temperature,
                extra_body={"enable_thinking": False}
            )

            #创建消息对象
            messages = [
                SystemMessage(content=ITEM_NAME_SYSTEM_PROMPT),
                HumanMessage(content=user_prompt)
            ]

            #调用llm
            response = llm.invoke(messages)
            item_name = response.content or ""

            #数据清洗
            item_name = (item_name.replace(" ", "")
                         .replace("\n", "")
                         .replace("\t", "")
                         .replace("\r", ""))

            #如果调用失败进行标题返回
            if not item_name:
                return file_title

            return item_name

        except Exception as e:
            self.logger.error(f"大模型调用异常：{e}")
            return file_title

    def _step_4_update_chunks(self, state: ImportGraphState, chunks: list[dict[str, str]], item_name: str):
        """
        核心作用：
            1. 全局状态更新：将item_name存入state，供下游所有节点直接使用
            2. 切片数据补全：为每个切片添加item_name字段，保证数据一致性
            3. 状态同步：更新state中的chunks，确保切片修改全局生效
        :param state: 流程状态对象
        :param chunks: 校验后的文本切片列表
        :param item_name: 步骤3识别并清洗后的标签
        """

        #遍历所有切片，并且加上标签
        for chunk in chunks:
            chunk["item_name"] = item_name

        #同步更新chunks和item到state
        state["chunks"] = chunks
        state["item_name"] = item_name

    def _step_5_generate_vectors(self, item_name: str) -> tuple[list, dict]:
        """
        核心说明：为商品名称生成 BGE-M3 稠密 + 稀疏双向量（Milvus 向量检索核心）
        :param item_name: 步骤 3 识别的标签
        :return: 稠密向量列表，稀疏向量字典
        """

        # 商品名称为空 → 直接返回空向量
        if not item_name:
            return None, None
        vectors = generate_embeddings([item_name])
        return vectors["dense"][0], vectors["sparse"][0]

    def _step_6_save_to_milvus(self, state: ImportGraphState, file_title: str, item_name: str, dense_vector,
                               sparse_vector):
        """
        将商品名称、文件标题、双向量持久化到 Milvus 向量数据库
        :param state: 流程图状态
        :param file_title: 文件标题
        :param item_name: 商品标签
        :param dense_vector: 稠密向量
        :param sparse_vector: 稀疏向量
        """
        try:
            #1.先获取Milvus客户端
            milvus_client = milvus_utils.get_milvus_client()
            if not milvus_client:
                self.logger.warning("Milvus客服端打开失败")
                return

            #2.创建集合
            collection_name = milvus_config.item_name_collection
            if not milvus_client.has_collection(collection_name):
                #没有集合则创建集合
                self._create_item_name_collection(collection_name,milvus_client)

            #3.幂等性处理
            safe_item_name = escape_milvus_string(item_name)
            #构建过滤表达式
            filter_name = f'item_name=="{safe_item_name}"'
            #删除表先前数据
            milvus_client.delete(collection_name=collection_name, filter=filter_name)

            #4.准备插入的数据
            data = {
                "item_name": item_name,
                "filter_name": filter_name
            }

            if dense_vector:
                data["dense_vector"] = dense_vector

            if sparse_vector:
                data["sparse_vector"] = sparse_vector

            #5.插入数据
            milvus_client.insert(collection_name=collection_name, data=[data])

            #6.状态更新，标签存在state
            state["item_name"] = item_name

        except Exception as e:
            self.logger.warning(f"数据存入Milvus失败，原因：{str(e)}", exc_info=True)

    def _create_item_name_collection(self,collection_name,milvus_client):
        #创建schema
        schema = milvus_client.create_schema(auto_id=True, enable_dynamic_field=True)

        #添加字段
        schema.add_field(
            field_name="pk",
            datatype=DataType.INT64,
            is_primary=True,
            auto_id=True
        )
        schema.add_field(
            field_name="file_title",
            datatype=DataType.VARCHAR,
            max_length=512
        )
        schema.add_field(
            field_name="item_name",
            datatype=DataType.VARCHAR,
            max_length=512
        )
        # 稠密向量，允许为空
        schema.add_field(
            field_name="dense_vector",
            datatype=DataType.FLOAT_VECTOR,
            dim=1024,
            nullable=True
        )
        # 稀疏向量，允许为空
        schema.add_field(
            field_name="sparse_vector",
            datatype=DataType.SPARSE_FLOAT_VECTOR,
            nullable=True
        )

        #添加索引
        index_params = milvus_client.prepare_index_params()

        #稠密向量
        #，先聚类分桶、再桶内暴力精确检索
        index_params.add_index(
            field_name="dense_vector",  # 字段名
            index_name="dense_vector_index",  # 索引名
            index_type="IVF_FLAT",  # 倒排暴力索引
            metric_type="COSINE",  # 余弦相似度
            params={"nlist": 128}  # 聚类数
        )

        #稀疏向量
        index_params.add_index(
            field_name="sparse_vector",  # 字段名
            index_name="sparse_vector_index",  # 索引名
            index_type="SPARSE_INVERTED_INDEX",  # 稀疏向量唯一支持类型
            metric_type="IP",  # 内积
            params={
                "inverted_index_algo": "DAAT_MAXSCORE",# 高效的稀疏检索算法
                "normalize": True,#内积 (IP) 等价于余弦相似度
                "quantization": "none"
                # 关闭量化，保持原始精度：模型生成的向量已经压缩的一半的精度了（BGE_FP16=1），这里就不再压缩了
            })

        # 4. 创建集合（Schema + 索引）
        milvus_client.create_collection(
            collection_name=collection_name,
            schema=schema,
            index_params=index_params
        )





