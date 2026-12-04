from pymilvus import MilvusClient, DataType

from config.milvus_config import milvus_config
from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import StateFieldError, MilvusError
from processor.import_processor.state import ImportGraphState
import logging

from utils.milvus_utils import get_milvus_client, escape_milvus_string


class NodeImportMilvus(BaseNode):
    """
    导入向量库节点：数据持久化
    """

    name = "node_import_milvus"

    def process(self, state: ImportGraphState):
        logging.info(f"{self.name}正在执行")

        #1.校验数据
        chunks_json_data, vector_dimension = self._step_1_check_input(state)

        #2.建立客户端+建表(如果没有的话)
        client = self._step_2_prepare_collection(vector_dimension)

        #3.幂等性，清理file_title旧数据
        self._step_3_clean_old_data(client, chunks_json_data)

        #4.插入数据
        updated_chunks = self._step_4_insert_data(client, chunks_json_data)

        #5.更新数据
        state["chunks"] = updated_chunks

        return state

    def _step_1_check_input(self, state: ImportGraphState):
        """
        判断chunks是否为空
        判断两种向量是否为空
        提取向量维度为下游做参数
        :param state: 流参数
        :return: chunks, vector_dimension
        """
        chunks = state.get("chunks")

        if not chunks:
            raise StateFieldError(field_name="chunks", message="chunks不能为空", expected_type=list)

        if not isinstance(chunks, list):
            raise StateFieldError(field_name="chunks", message="chunks数据类型不正确", expected_type=list)

        first_chunk = chunks[0]

        if "dense_vector" not in first_chunk:
            raise StateFieldError(field_name="chunks", message="错误: 数据中缺失dense_vector字段")

        if "sparse_vector" not in first_chunk:
            raise StateFieldError(field_name="chunks", message="错误: 数据中缺失sparse_vector字段")

        data_vector = len(first_chunk["dense_vector"])

        return chunks, data_vector

    def _step_2_prepare_collection(self, vector_dimension: int):
        """
        创建Minvus客户端，如果有表则退出，没有则手动创建
        :param vector_dimension:向量维度
        :return:返回客户端
        """

        client = get_milvus_client()
        if not client:
            self.logger.error("Milvus 连接失败")
            raise MilvusError("Milvus 连接失败")

        collection_name = milvus_config.chunks_collection
        if not client.has_collection(collection_name):
            self._create_chunks_collection(client, collection_name, vector_dimension)

        return client

    def _create_chunks_collection(self, client: MilvusClient, collection_name: str, vector_dimension: int):

        #1.创建schema
        schema = client.create_schema(auto_id=True,enable_dynamic_field=True)#开自生成主键，动态字段

        #2.创建列
        schema.add_field(field_name="chunk_id", datatype=DataType.INT64, is_primary=True, auto_id=True)
        schema.add_field(field_name="title", datatype=DataType.VARCHAR, max_length=100)#切片标题
        schema.add_field(field_name="content", datatype=DataType.VARCHAR, max_length=65535)#切片内容
        schema.add_field(field_name="parent_title", datatype=DataType.VARCHAR, max_length=100)  # 父标题
        schema.add_field(field_name="part", datatype=DataType.INT8)  # 分片编号
        schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=100)  # 源文件标题
        schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=100)  # 商品名称（幂等性依据）
        schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)  # 稀疏向量
        schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=vector_dimension)  # 稠密向量

        #3.创建索引
        index_params = client.prepare_index_params()
        # 稠密向量索引
        index_params.add_index(
            field_name="dense_vector",
            index_name="dense_vector_index",
            index_type="AUTOINDEX",
            metric_type="COSINE"
        )
        # 稀疏向量索引
        index_params.add_index(
            field_name="sparse_vector",
            index_name="sparse_inverted_index",
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="IP",
            params={"inverted_index_algo": "DAAT_MAXSCORE", "normalize": True, "quantization": "none"}
        )

        # 创建集合
        client.create_collection(
            collection_name=collection_name,
            schema=schema,
            index_params=index_params
        )

    def _step_3_clean_old_data(self, client: MilvusClient, chunks_json_data: list):
        """
        幂等性删除
        :param client: 客户端
        :param chunks_json_data: 数据
        :return:
        """

        file_title = chunks_json_data[0].get("file_title")

        self._clean_chunks_by_file_title(file_title,client)

    def _clean_chunks_by_file_title(self, file_title: str, client: MilvusClient):
        try:
            #转义
            file_title = escape_milvus_string(file_title)
            client.delete(
                collection_name=milvus_config.chunks_collection,
                filter=f"file_title=='{file_title}'"
            )
        except Exception as e:
            self.logger.error(f"Milvus 数据删除失败: {str(e)}")
            raise MilvusError(f"Milvus 数据删除失败: {str(e)}")

    def _step_4_insert_data(self, client: MilvusClient, chunks_json_data: list):
        """
        批量插入数据并且主键回连
        :param client: 客户端
        :param chunks_json_data: 数据
        :return: 切片列表
        """

        #1.填充part字段
        data_to_insert = []
        for item in chunks_json_data:
            item_copy = item.copy()
            if "part" not in item_copy:
                item_copy["part"] = 0

            # 添加到待插入列表
            data_to_insert.append(item_copy)

        #2.批量插入
        insert_result = client.insert(collection_name=milvus_config.chunks_collection, data=data_to_insert)
        insert_count = insert_result.get('insert_count', 0)

        #3.回填
        inserted_ids = insert_result.get('ids', [])
        if inserted_ids:
            for idx, item in enumerate(chunks_json_data):
                item['chunk_id'] = str(inserted_ids[idx])

        return chunks_json_data






