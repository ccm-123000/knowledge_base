RERANK_MAX_TOPK = 10
RERANK_MIN_TOPK = 3
RERANK_GAP_ABS = 0.25
RERANK_GAP_RATIO = 0.5
from processor.query_processor.base import NodeBase
from processor.query_processor.state import QueryGraphState
from tool.logger import logger
from utils.reranker_http_utils import rerank_documents


class NodeRerank(NodeBase):
    """
    节点功能：使用 Cross-Encoder 模型对 RRF 后的结果进行精确打分重排。
    """

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_rerank"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        合并三种回答检索结果,在进行Rerank模型排序,最后断崖检测
        :param state: 工作流状态对象
        :return: 更新后的状态对象
        """

        # TODO
        logger.info(f"【{self.name}】节点逻辑")

        #1.合并来源结果
        merged_multi_docs = self._step_1_merge_multi_source_docs(state)

        #2.Rerank排序
        rerank_docs = self._step_2_rerank_merged_docs(state, merged_multi_docs)

        #3.断崖检测
        cutoff_docs = self._step_3_cliff_cutoff(rerank_docs)

        #4。更新状态

        return state

    def _step_1_merge_multi_source_docs(self, state: QueryGraphState):
        """
        合并来源三种结果
        :param state:
        :return: 返回合并文档
        """

        final_docs = []

        for rrf in state.get("rrf_chunks"):
            format_rrf_doc = {
                "title": rrf.get("title"),
                "content": rrf.get("content"),
                "chunk_id": rrf.get("chunk_id"),
                "url":None,
                "source":"local"
            }
        final_docs.append(format_rrf_doc)

        for web in state.get("web_search_docs"):
            format_web_doc = {
                "title": web.get("title"),
                "content": web.get("snippet"),
                "chunk_id": None,
                "url": web.get("url"),
                "source":"web"
            }
        final_docs.append(format_web_doc)

        return final_docs

    def _step_2_rerank_merged_docs(self, state: QueryGraphState, merged_multi_docs):
        """
        进行rerank排序
        :param state: 更新需要状态
        :param merged_multi_docs: 合并后的文档
        :return: 返回排序后的结果
        """

        try:
            source_docs = []

            query = state.get("rewritten_query")
            content =  [doc.get["content"] for doc in merged_multi_docs]

            # 调用Rerank模型进行排序
            rerank_scores = rerank_documents(query, content)

            scored_docs = []
            for doc, score in zip(merged_multi_docs, rerank_scores):
                scored_docs.append({
                    "content": doc.get("content"),
                    "title": doc.get("title"),
                    "chunk_id": doc.get("chunk_id"),
                    "url": doc.get("url"),
                    "source": doc.get("source"),
                    "score": float(score),
                })

                #排序，由高到低
                sorted_score_docs = sorted(
                    scored_docs,
                    key=lambda x: x["score"],
                    reverse=True
                )

                return sorted_score_docs

        except Exception as e:
            logger.error(f"Rerank 重排序失败: {str(e)}")
            return [{**merged_multi_docs, "score": None}]

    def _step_3_cliff_cutoff(self, state: QueryGraphState,ranked_docs):
        """
        断崖检测
        :param state:
        :return:
        """

        if not ranked_docs:
            return []

        upper_bound = min(RERANK_MAX_TOPK, len(ranked_docs))
        lower_bound = min(RERANK_MIN_TOPK, upper_bound)

        cutoff_pos = upper_bound

        for idx in range(lower_bound - 1, upper_bound - 1):
            current_score = ranked_docs[idx].get("score")
            next_score = ranked_docs[idx + 1].get("score")

            if current_score is None or next_score is None:
                continue


            abs_gap = current_score - next_score

            rel_gap = abs_gap / (abs(current_score) + 1e-6)

            if abs_gap >= RERANK_GAP_ABS or rel_gap >= RERANK_GAP_RATIO:
                cutoff_pos = idx + 1
                logger.debug(f"断崖检测: 位置 {idx + 1}, abs_gap={abs_gap:.4f}, rel_gap={rel_gap:.4f}")
                break

        return ranked_docs[:cutoff_pos]

