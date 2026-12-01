import re

import json

from path import Path

from processor.import_processor.base import BaseNode, setup_logging
from processor.import_processor.exceptions import StateFieldError
from processor.import_processor.state import ImportGraphState
import logging
from langchain_text_splitters import RecursiveCharacterTextSplitter




class NodeDocumentSplit(BaseNode):
    """
    文档切分节点：智能文档切片
    """

    name = "node_document_split"

    def process(self, state: ImportGraphState):
        """
        节点：文档切分（node_document_split）
        整体流程：加载输入→按MD标题初切→长切短合→统计输出→结果备份
        核心目的：将长MD文档切分为长度适中的Chunk，适配大模型上下文窗口和向量检索
        后续扩展点：可在各步骤间新增Chunk元信息补充、自定义切分规则、向量入库前置处理等

        必要参数：md_content、file_title
        更新参数：chunks

        :param state: 工作流状态对象
        :return: 更新后的状态对象
        """
        logging.info(f"{self.name}正在执行")

        #1.加载文件，并进行基本数据清洗
        content,file_title=self._step_1_loadfile_output(state)

        #2.进行标题切分
        sections, title_count, lines_count=self._step_2_split_by_titles(content,file_title)

        #3.对无标题进行切分
        sections=self._step_3_handle_no_title(content, sections, title_count, file_title)

        #4.Chunk进行精细化切分
        sections=self._step_4_refine_chunks(sections)

        #5.打印日志，分析切分报告
        self._step_5_print_stats(lines_count,sections)

        #6.本地Json备份
        self._step_6_backup(state,sections)

        state["chunks"] = sections

        return state

    def _step_1_loadfile_output(self, state: ImportGraphState)->tuple[str,str]:
        """
        【步骤1】获取并预处理输入数据
        功能：从状态字典中提取MD内容/文件标题/最大长度，做基础标准化
        :param state: 项目状态字典（ImportGraphState），包含md_content等核心键
        :return: 标准化后的MD内容/文件标题
        """

        #1.校验非空
        load_content=state.get("md_content")
        if not load_content:
            raise StateFieldError(field_name="md_content",message="md内容不存在",expected_type=str)

        load_title=state.get("file_title")
        if not load_title:
            raise StateFieldError(field_name="file_title",message="md标题不存在",expected_type=str)

        #2.标准化输出
        load_content=load_content.replace("/r/n","/n").replace("/r","/n")

        return load_content,load_title

    def _step_2_split_by_titles(self, content: str, file_title: str) -> tuple[list[dict[str, str]], int, int]:
        """

        :param content: 标准化后的MD完整内容（字符串）
        :param file_title: 所属文件标题，用于标记章节归属
        :return: 切分后的章节列表/有效标题数量/原始文本总行数
        """

        title_pattern = r'^\s*#{1,6}\s+.+'

        #初始化数据
        lines = content.split("\n")
        sections = []  #章节列表
        title_count=0 #标题数量
        current_lines=[] #当前标题与下一个标题之间的内容
        current_title="" #当前标题
        in_code_block=False #当前是否在代码块

        #定义刷新缓存函数
        def _flush_section():
            if not current_lines:
                return
            sections.append({
                "title": current_title,
                "content": "/n".join(current_lines),
                "file_title": file_title
            })

        for line in lines:
            stripped_line = line.strip()#清空这行的收尾空格

            #判断是否为代码块
            if stripped_line.startswith("```") or stripped_line.startswith("~~~"):
                in_code_block=not in_code_block
                current_lines.append(line)
                continue

            #判断是否为标题
            is_valid_title=(not in_code_block) and re.match(title_pattern, line)
            if is_valid_title:
                _flush_section()
                current_title=stripped_line
                current_lines=[current_title]
                title_count+=1
                self.logger.info(f"识别标题：{current_title}")
            else:
                # 普通行
                current_lines.append(line)

        _flush_section()
        self.logger.info(f"文档粗切（按标题切分）完成，共{len(sections)}个章节，标题数量是{title_count}，文本共有{len(lines)}行")
        return sections, title_count, len(lines)

    def _step_3_handle_no_title(self, content: str, sections: list[dict[str, str]], title_count: int, file_title: str) -> list[dict[str, str]]:
        """
        若MD中未识别到任何标题，将全文作为一个整体处理
        :param content: 标准化后的MD完整内容
        :param sections: 步骤2切分后的章节列表
        :param title_count: 步骤2识别的有效标题数量
        :param file_title: 所属文件标题
        :return: 兜底后的章节列表
        """

        if title_count == 0:
            # 无标题情况：替换为单章节，标题为"无标题"
            self.logger.warning(f"步骤3：未识别到任何MD标题，将全文作为单个章节处理，文件：{file_title}")
            return [{"title": "无标题", "content": content, "file_title": file_title}]
            # 有标题情况：直接返回步骤2的结果
        self.logger.debug(f"步骤3：检测到{title_count}个有效标题，无需兜底处理")
        return sections

    def _step_4_refine_chunks(self, sections: list[dict[str, str]]) -> list[dict[str, str]]:
        """
        【步骤4】Chunk精细化处理（核心：长切短合，适配大模型/检索）
        执行流程：1.切分超长章节 2.合并过短章节 3.父标题兜底（适配Milvus向量库schema）
        :param sections: 步骤3处理后的章节列表
        :return: 长度适中、低碎片化的最终Chunk列表
        """

        # 阶段1：切分超长章节 → 所有章节长度控制在最大长度内
        refined_split = []
        for sec in sections:
            # 对每个章节执行超长切分，结果平铺加入列表（避免嵌套）
            refined_split.extend(self._split_long_section(sec))
        self.logger.info(f"步骤4-1：超长章节切分完成，共生成{len(refined_split)}个初始子Chunk")

        # 阶段2：合并过短章节 → 减少碎片化，提升后续检索/大模型调用效果
        final_sections = self._merge_short_sections(refined_split)
        self.logger.info(f"步骤4-2：过短章节合并完成，最终得到{len(final_sections)}个Chunk")

        # 阶段3：父标题兜底 → 适配Milvus向量库schema（parent_title为必填字段）
        # 兜底规则：无parent_title则用自身title，title也无则填空字符串
        for sec in final_sections:
            if not sec.get("parent_title"):
                sec["parent_title"] = sec.get("title") or ""
        self.logger.debug(f"步骤4-3：父标题兜底完成，所有Chunk均包含parent_title字段")

        return final_sections

    def _split_long_section(self, section: dict[str, str]) -> list[dict[str, str]]:
        """
        :param section: 原始章节字典，必须包含content键，可选title/file_title等
        :return: 切分后的子章节列表，每个子章节带父标题/序号等元信息
        """

        # 内容空值兜底：无内容直接返回原章节
        content = section.get("content", "")
        # 长度未超限，无需切分，直接返回原章节（列表格式保持统一）
        if len(content) <= self.config.max_content_length:
            return [section]

        #提取标题，用来组装Chunk前缀
        title=section.get("title","")
        # 标题前缀：带空行分隔，与正文区分开
        prefix = f"{title}\n\n" if title else ""
        # 计算正文可用长度：总长度 - 标题前缀长度（避免标题占满Chunk额度）
        available_len=self.config.max_content_length - len(prefix)
        # 极端情况：标题长度超过阈值，无法切分，返回原章节
        if available_len <= 0:
            self.logger.warning(f"章节标题过长，无法切分：{title[:20]}...")
            return [section]


        body = content
        if title and content.lstrip().startswith(title):
            body=body[body.find(title)+len(title):].lstrip()

        #初始化Langchain分割器
        splitter=RecursiveCharacterTextSplitter(
            chunk_size=available_len,  # 正文部分最大长度（已扣除标题）
            chunk_overlap=0,  # 无重叠：按标题切分后语义完整，无需重叠
            # 先用第一个分隔符进行切分，切分后如果某个 Chunk 还是超过 chunk_size，则继续用下一个优先级的分隔符切分
            separators=["\n\n", "\n", "。", "！", "？", "；", ".", "!", "?", ";", " "],
        )
        #切分正文并组装子章节（带完整元信息，便于溯源）
        sub_sections = []

        for idx,chunk in enumerate(splitter.split_text(body),start=1):
            text=chunk.strip()
            if not text:
                continue
            #组装内容：标题+子内容
            full_text=(prefix+text).strip()

            sub_sections.append({
                "title": f"{title}-{idx}" if title else f"chunk-{idx}",
                "content": full_text,
                "parent_title": title,
                "part":idx,
                "file_title": section.get("file_title")
            })

            self.self.logger.debug(f"超长章节切分完成：{title} → 生成{len(sub_sections)}个子Chunk")
            return sub_sections

    def _merge_short_sections(self, sections: list[dict[str, str]]) -> list[dict[str, str]]:
        """
        :param sections: 待合并的Chunk列表（通常是_split_long_section切分后的结果）
        :return: 合并后的Chunk列表，长度适中，保留元信息
        """

        # 边界处理：空列表直接返回，避免后续索引报错
        if not sections:
            self.logger.debug("待合并Chunk列表为空，直接返回")
            return []

        merged_sections = []#最终结果
        current_chunk=None#当前合并的块

        for sec in sections:
            if current_chunk is None:
                current_chunk = sec
                continue

            #检查合并条件
            is_same_parent=current_chunk.get("parent_title") == sec.get("parent_title")
            is_current_short=len(sec["content"]) < self.config.max_content_length

            if is_same_parent and is_current_short:
                #合并前将内容前的标题给去除
                parent_title = sec.get("parent_title","")
                next_content=sec.get("content")
                if parent_title and next_content.startswith(parent_title):
                    next_content=next_content[len(parent_title):].lstrip()

                #去除完后，合并上一块
                current_chunk["content"] += "\n\n" + next_content

                #更新序号
                # 更新子Chunk序号：保留最新序号，便于溯源
                if "part" in sec:
                    current_chunk["part"] = sec["part"]
                self.logger.debug(
                    f"合并短Chunk：{current_chunk.get('parent_title')} → 累计长度{len(current_chunk['content'])}")

            else:
                # 不满足合并条件：将当前块加入结果，切换为新的待合并块
                merged_sections.append(current_chunk)
                current_chunk = sec

        # 循环结束后，将最后一个待合并块加入结果
        if current_chunk is not None:
            merged_sections.append(current_chunk)

        self.logger.debug(f"短Chunk合并完成：原{len(sections)}个 → 合并后{len(merged_sections)}个")
        return merged_sections

    def _step_5_print_stats(self, lines_count: int, sections: list[dict[str, str]]) -> None:
        """

        :param lines_count: MD原始文本总行数
        :param sections: 最终处理后的Chunk列表
        """
        chunk_num = len(sections)
        # 输出核心统计信息：原始行数/最终Chunk数/首个Chunk预览
        self.logger.info("-" * 50 + " 文档切分统计信息 " + "-" * 50)
        self.logger.info(f"MD原始文本总行数：{lines_count}")
        self.logger.info(f"最终生成Chunk数量：{chunk_num}")

    def _step_6_backup(self, state: ImportGraphState, sections: list[dict[str, str]]) -> None:
        """
        【步骤6】Chunk结果本地JSON备份（便于调试/问题排查，保留处理结果）
        :param state: 项目状态字典，需包含md_dir（备份目录）
        :param sections: 最终处理后的Chunk列表
        """

        try:
            # 拼接备份文件路径：固定文件名，便于查找
            backup_path = Path(state.get("md_path")).parent / f'{state.get("file_title")}_chunks.json'
            # 写入JSON文件：保留中文/格式化缩进，便于人工查看
            with open(backup_path, "w", encoding="utf-8") as f:

                json.dump(
                    sections,
                    f,
                    # 开启 True："title": "\u4e00\u7ea7\u6807\u9898"（乱码，无法直接看）；
                    # 开启 False："title": "一级标题"（正常中文，人工可直接阅读）。
                    ensure_ascii=False,  # 保留中文，不转义为\u编码
                    indent=2  # 格式化缩进，便于阅读
                )
            self.logger.info(f"步骤6：Chunk结果备份成功，备份文件路径：{backup_path}")
        except Exception as e:
            # 备份失败仅记录日志，不终止主流程
            self.logger.error(f"步骤6：Chunk结果备份失败，错误信息：{str(e)}", exc_info=False)
if __name__ == "__main__":

    setup_logging()

    md_path = r"D:\python project\pyGit\knowledge_base\output\H3C LA2608室内无线网关 用户手册-6W100-整本手册\auto\H3C LA2608室内无线网关 用户手册-6W100-整本手册.md"
    with open(md_path, "r", encoding="utf-8") as f:
        md_content = f.read()

    init_state = {
        "md_path": md_path,
        "md_content": md_content,
        "file_title": "H3C LA2608室内无线网关 用户手册-6W100-整本手册.md"
    }
    # 执行文档切分节点
    node_document_split = NodeDocumentSplit()
    result = node_document_split(init_state)

    logging.getLogger().info(json.dumps(result, ensure_ascii=False, indent=4))



