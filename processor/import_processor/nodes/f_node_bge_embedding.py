
import json
from processor.import_processor.base import BaseNode, setup_logging
from processor.import_processor.exceptions import StateFieldError
from processor.import_processor.state import ImportGraphState
import logging
from utils.embedding_utils import generate_embeddings
class NodeBGEEmbedding(BaseNode):
    """
    混合向量化节点：使用 BGE-M3 模型将文本转换为向量
    """

    name = "node_bge_embedding"

    def process(self, state: ImportGraphState):
        """
        1.避免一次性处理过多数据导致显存溢出（OOM）。
        2.将 item_name 和 content 拼接，增强语义（商品名作为核心特征前置）。
        3.调用模型批量生成 Dense（稠密）和 Sparse（稀疏）向量。
        :param state: chunk,待向量化的块
        :return: 返回一个具有双重向量的字典列表
        """
        logging.info(f"{self.name}正在执行")
        #1.校验参数
        chunks=self._step_1_validate_inputs(state)

        #2.生成向量
        output_data = self._step_2_generate_embeddings(chunks)


        #3.更新全局状态
        state["chunks"] = output_data
        return state

    def _step_1_validate_inputs(self, state: ImportGraphState):
        chunks = state.get("chunks")
        if not chunks:
            raise StateFieldError(field_name="chunks", message="chunks不能为空", expected_type=list)

        if not isinstance(chunks, list):
            raise StateFieldError(field_name="chunks", message="chunks数据类型不正确", expected_type=list)

        return chunks

    def _step_2_generate_embeddings(self, chunks):
        output_data = []
        max_size = 5
        for i in range(0,len(chunks),max_size):
            batch_text = chunks[i:i+max_size]
            input_texts = []
            for text in batch_text:
                item_name = text["item_name"]
                content = text["content"]
                input_texts.append(f"{item_name}\n{content}" if item_name else content)

            docs_embeddings = generate_embeddings(input_texts)

            for j,doc in enumerate(batch_text):
                item=doc.copy()
                item["dense_vector"] = docs_embeddings["dense"][j]
                item["sparse_vector"] = docs_embeddings["sparse"][j]
                output_data.append(item)

            self.logger.info(f"成功获取第 {i + 1}-{min(i + len(batch_text), len(chunks))} 项的嵌入。")

        return output_data

if __name__ == "__main__":
    setup_logging()

    json_path = r"D:\python project\pyGit\knowledge_base\output\H3C LA2608室内无线网关 用户手册-6W100-整本手册\auto\H3C LA2608室内无线网关 用户手册-6W100-整本手册.md_chunks.json"
    with open(json_path, "r", encoding="utf-8") as f:
        state_json = f.read()

    state = json.loads(state_json)

    init_state = {
        "chunks": state.get("chunks")
    }

    # 执行核心处理流程
    node_bge_embedding = NodeBGEEmbedding()
    result = node_bge_embedding(init_state)

    logging.getLogger().info(json.dumps(result, ensure_ascii=False, indent=4))


