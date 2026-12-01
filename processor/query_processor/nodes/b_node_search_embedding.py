from config.milvus_config import milvus_config
from processor.query_processor.base import NodeBase, T
from processor.query_processor.state import QueryGraphState
from tool.logger import logger
from utils.embedding_utils import generate_embeddings
from utils.milvus_utils import create_hybrid_search_requests, get_milvus_client, hybrid_search


class NodeSearchEmbedding(NodeBase):
    """
    节点功能：基于已确认主体名+改写后的用户问题，执行Milvus向量数据库混合检索
    """
    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_search_embedding"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        节点逻辑
        对llm改的问题进行向量化检索，以item_name做标量过滤，再做向量相似度计算
        :param state: 
            "rewritten_query": str,   # step4改写后的完整用户问题（含商品名）
            "item_names": list[str],  # step7已确认的标准化商品名列表
        :return: 
            "embedding_chunks": List[Dict]  # Milvus检索结果列表，无结果则为空列表
                                            # 每个元素为一条匹配的向量数据，含业务字段
        """
        logger.info(f"【{self.name}】节点逻辑")
        try:
            query = state.get("rewritten_query")
            item_names = state.get("item_names", [])

            # 校验query不能为空
            if not query:
                logger.warning("rewritten_query 为空，跳过向量检索")
                return {"embedding_chunks": []}

            # 生成问题向量化，入参必须是列表
            embeddings = generate_embeddings([query])
            dense_vec = embeddings.get("dense")[0]
            sparse_vec = embeddings.get("sparse")[0]

            # 获取Milvus的集合
            collection_name = milvus_config.chunks_collection

            # 安全构造item_name过滤表达式，转义双引号，防止语法错误
            expr = None
            if item_names:
                quoted_items = []
                for name in item_names:
                    escaped_name = name.replace('"', '\\"')
                    quoted_items.append(f'"{escaped_name}"')
                expr = f'item_name in [{", ".join(quoted_items)}]'
                logger.info(f"过滤条件: {expr}")
            else:
                logger.info("未指定商品名过滤，将全库检索")

            # 构造请求对象
            reqs = create_hybrid_search_requests(
                dense_vector=dense_vec,
                sparse_vector=sparse_vec,
                expr=expr,
                limit=10
            )

            # 执行向量化搜索
            logger.info("开始执行向量化搜索")
            client = get_milvus_client()
            res = hybrid_search(
                client=client,
                collection_name=collection_name,
                reqs=reqs,
                output_fields=["item_name", "chunk_id", "content"],
                ranker=(0.8, 0.2)
            )
            return {"embedding_chunks": res[0] if res else []}

        except Exception as e:
            logger.exception(f"向量搜索失败: {e}")
            return {"embedding_chunks": []}
