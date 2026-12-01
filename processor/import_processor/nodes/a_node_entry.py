import logging
from pathlib import Path


from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import StateFieldError, FileProcessingError, ValidationError
from processor.import_processor.state import ImportGraphState

class NodeEntry(BaseNode):
    """
    入口节点：任务分发
    """

    name = "node_entry"

    def process(self, state: ImportGraphState):
        logging.info(f"{self.name}正在执行")
        """
        1.接收状态: 获取 `import_file_path`。
        2.判断类型: 检查文件后缀是 `.pdf` 还是 `.md`。
        3.设置标记: 更新 state 中的 `is_pdf_read_enabled/pdf_path` 或 `is_md_read_enabled/md_path`，供主图路由使用。
        4.提取标题: 从文件名中提取 `file_title`，后续作为元数据。
        :param state:import_file_path
        :return:`is_pdf_read_enabled/pdf_path` 或 `is_md_read_enabled/md_path` 、`file_title`
        """
        #1.获取文件
        import_file_path=state.get("import_file_path")

        if import_file_path is None:
            raise StateFieldError(field_name=import_file_path,expected_type=str)

        #2.把字符串路径转成面向对象的路径实例
        import_file_path_obj=Path(import_file_path)

        if not import_file_path_obj.exists():
            raise FileProcessingError(field_name=import_file_path,expected_type=str)

        #3.检查该文件的后缀
        if import_file_path_obj.suffix==".pdf":
            state["is_pdf_read_enabled"]=True
            state["pdf_path"]=import_file_path
        elif import_file_path_obj.suffix==".md":
            state["is_md_read_enabled"]=True
            state["md_path"]=import_file_path
        else:
            raise ValidationError(message=f"该文件的后缀格式{import_file_path_obj.suffix}不支持")

        #4.上传标题
        state["file_title"]=import_file_path_obj.stem
        #5.输出目录：优先使用调用方（如 web 导入接口）传入的 file_dir，
        #   未传入时退回到源文件同级的 output 目录
        if not state.get("file_dir"):
            state["file_dir"]=str(import_file_path_obj.parent / "output")
        return state

