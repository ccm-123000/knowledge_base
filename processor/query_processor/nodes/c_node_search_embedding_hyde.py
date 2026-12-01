from config.milvus_config import milvus_config
from processor.query_processor.base import NodeBase
from processor.query_processor.prompt.search_embedding_hyde import HYDE_PROMPT
from processor.query_processor.state import QueryGraphState
from tool.logger import logger
from utils.embedding_utils import generate_embeddings
from utils.llm_utils import get_llm_client
from utils.milvus_utils import create_hybrid_search_requests, get_milvus_client,hybrid_search


class NodeSearchEmbeddingHyde(NodeBase):
    """
    节点功能：HyDE (Hypothetical Document Embedding)
    先让 LLM 生成假设性答案，再对答案进行向量检索，提高召回率。
    """

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_search_embedding_hyde"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        将问题先让大模型生成假设文档，然后在将问题+假设文档拼接后进行向量化，在进行向量检索，以解决短查询语义稀疏问题。

        :param state: 会话状态字典，包含 rewritten_query, item_names
        :return: 包含 hyde_embedding_chunks (检索结果) 和 hyde_doc (假设文档) 的字典
        """

        # TODO
        logger.info(f"【{self.name}】节点逻辑")

        query = state.get("rewritten_query")
        item_names = state.get("item_names")

        try:
            #生成假设文档
            hyde_doc = self._step_1_create_hyde_doc(query)

            #拼接问题+假设文档
            res = self._step_2_search_embedding_hyde(hyde_doc,query,item_names)

            #封装结果
            return {
                "hyde_embedding_chunks": res,
                "hyde_doc": hyde_doc,
            }
        except Exception as e:
            logger.exception(f"假设性文档向量搜索失败: {e}")
            return {}

    def _step_1_create_hyde_doc(self,query):
        """
        使用大模型生成假设性文档，用该文档对原文档进行向量检索
        :param query: 改写后的问题
        :return: 假设性文档
        """

        logger.info("步骤1: 开始生成假设性文档")
        try:
            llm = get_llm_client()
            hyde_prompt = HYDE_PROMPT.format(rewritten_query=query)
            hyde_doc = llm.invoke(hyde_prompt).content
            return hyde_doc

        except Exception as e:
            logger.exception(f"步骤1: 生成假设文档失败: {e}")
            raise e

    def _step_2_search_embedding_hyde(self,hyde_doc,query,item_names):
        """
        对生成的问题+假设性文档进行向量化，并在向量库进行检索
        :param hyde_doc: 假设性文档
        :param query: 生成的新问题
        :param item_names: 商品名称
        :return: 检索结果列表
        """
        try:
            #拼接
            combined_text = hyde_doc+" "+query

            #向量化
            embeddings = generate_embeddings([combined_text])
            dense_ves = embeddings.get("dense_ves")[0]
            sparse_vec = embeddings.get("sparse")[0]

            #导入向量库名称
            collection_name = milvus_config.chunks_collection

            #安全构造item_name过滤表达式，转义双引号，防止语法错误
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

            #构造请求对象
            reqs = create_hybrid_search_requests(
                dense_vector=dense_ves,
                sparse_vector=sparse_vec,
                expr=expr,
                limit=10
            )

            #进行向量检索
            logger.info(f"开始执行向量化搜索")
            client = get_milvus_client()
            res = hybrid_search(
                client=client,
                collection_name=collection_name,
                reqs=reqs,
                output_fields=["chunk_id","content","item_name"],
                ranker=(0.8, 0.2)
            )

            return res[0] if res else []

        except Exception as e:
            logger.error(f"步骤2: 检索过程发生异常: {e}")
            raise e

