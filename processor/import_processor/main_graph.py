from processor.import_processor.base import setup_logging
from processor.import_processor.nodes.a_node_entry import NodeEntry
from processor.import_processor.nodes.b_node_pdf_to_md import NodePDFToMD
from processor.import_processor.nodes.c_node_md_img import NodeMDImg
from processor.import_processor.nodes.d_node_document_split import NodeDocumentSplit
from processor.import_processor.nodes.e_node_item_name_recognition import NodeItemNameRecognition
from processor.import_processor.nodes.f_node_bge_embedding import NodeBGEEmbedding
from processor.import_processor.nodes.g_node_import_milvus import NodeImportMilvus
from processor.import_processor.state import ImportGraphState

from langgraph.constants import END
from langgraph.graph import StateGraph
class KBImportWorkflow:
    """
    知识库工作流
    """
    def __init__(self,config=None):
        """
        初始化工作流
        """
        self.__compiled_graph = None
    @property
    def graph(self):
        """懒加载：只在第一次使用时编译图"""
        if self.__compiled_graph is None:
            self.__compiled_graph=self.build_graph()
        return self.__compiled_graph

    @staticmethod
    def route_after_entry(state:ImportGraphState) -> str:
        """
        入口函数执行完后的路由函数
        :param state: 当前节点状态
        :return: 返回下一个节点的名称
        """
        if state.get("is_node_pdf_to_md"):
            return "node_pdf_to_md"
        elif state.get("is_node_md_img"):
            return "node_md_img"
        else:
            return END

    def build_graph(self):
        """
        创建主图
        :return:编译后的图
        """
        #1.先初始化一张图
        graph=StateGraph(ImportGraphState)

        #2.注册节点到工作流
        graph.add_node("node_entry",NodeEntry())
        graph.add_node("node_pdf_to_md",NodePDFToMD())
        graph.add_node("node_md_img",NodeMDImg())
        graph.add_node("node_document_split",NodeDocumentSplit())
        graph.add_node("node_item_name_recognition",NodeItemNameRecognition())
        graph.add_node("node_bge_embedding",NodeBGEEmbedding())
        graph.add_node("node_import_milvus",NodeImportMilvus())

        #3.设置图的第一个节点入口
        graph.set_entry_point("node_entry")

        #4.注册条件边
        graph.add_conditional_edges(
            "node_entry",
            self.route_after_entry,
            {
                "node_pdf_to_md":"node_pdf_to_md",
                "node_md_img":"node_md_img",
                END:END
            }
        )

        #5.注册顺序边
        graph.add_edge("node_pdf_to_md","node_md_img")
        graph.add_edge("node_md_img","node_document_split")
        graph.add_edge("node_document_split","node_item_name_recognition")
        graph.add_edge("node_item_name_recognition","node_bge_embedding")
        graph.add_edge("node_bge_embedding","node_import_milvus")
        graph.add_edge("node_import_milvus",END)

        #6.编译工作流
        return graph.compile()

    # processor/import_processor/main_graph.py

    def run(self, state: ImportGraphState, stream: bool = False):

        if stream:
            # return self.graph.stream(state, stream_mode="values")
            return self.graph.stream(state)
        else:
            return self.graph.invoke(state)


if __name__ == "__main__":
    setup_logging()

    workflow = KBImportWorkflow()
    #workflow_graph = workflow.graph
    init_state={"import_file_path":r"C:\Users\ASUS\Desktop\掌柜智库课件0525\2.资料\04-设备手册汇总\doc\H3C LA2608室内无线网关 用户手册-6W100-整本手册.pdf"}
    workflow.run(init_state)
    for event in workflow.run(init_state, stream=True):
        print(f"state: {event}")


