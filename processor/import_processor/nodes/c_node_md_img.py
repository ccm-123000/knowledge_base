import base64
import pathlib
import json
import re
from collections import deque
from datetime import time
from encodings.base64_codec import base64_decode

from anyio import current_time
from langchain_openai import ChatOpenAI
from minio import Minio
from minio.deleteobjects import DeleteObject
from openai.types import chat_model

from config.llm_config import llm_config
from config.minio_config import minio_config
from processor.import_processor.base import BaseNode, setup_logging
from processor.import_processor.exceptions import StateFieldError, FileProcessingError
from processor.import_processor.state import ImportGraphState
import logging
import os
import time
from utils.minio_utils import minio_client, get_minio_client

class NodeMDImg(BaseNode):
    """
    MarkDown图片处理节点：多模态图片理解
    """

    name = "node_md_img"

    def process(self, state: ImportGraphState):
        """
        MD文件图片处理核心节点
        核心流程：
        1. 获取MD内容、文件路径、图片文件夹路径
        2. 扫描图片文件夹，筛选MD中实际引用的支持格式图片
        3. 调用多模态大模型为图片生成内容摘要
        4. 将图片上传至MinIO，替换MD中本地图片路径为MinIO访问URL，并填充图片摘要
        5. 备份原MD文件，保存处理后的新MD文件并更新状态

        :param state: md_path、md_content
        :return: md_path、md_content

        :param state:
        :return:
        """
        logging.info(f"{self.name}正在执行")
        #1.参数处理
        md_content,md_path_obj,images_dir=self._step_1_get_context(state)
        print(f"content:{md_content},md_path_obj:{md_path_obj},images_dir:{images_dir}")
        #2.扫描图片
        target_images = self._step_2_scan_images(md_content, images_dir)
        print()
        # #3.生成摘要
        summaries = self._step_3_generate_summaries(md_path_obj.stem, target_images)
        # #4.上传到minio
        new_md_content = self._step_4_upload_and_replace(md_path_obj.stem, target_images, summaries, md_content)
        #5.保存备份到md
        new_md_file_name = self._step_5_backup_new_md_file(state['md_path'], new_md_content)

        # 步骤6：更新state状态值
        state["md_content"] = new_md_content
        state["md_path"] = new_md_file_name
        return state

    def _step_1_get_context(self, state: ImportGraphState):
        md_path = state.get('md_path')
        if not md_path:
            raise StateFieldError(field_name="md_path", expected_type=str)

        md_path_obj = pathlib.Path(md_path)
        if not md_path_obj.exists():
            raise FileProcessingError(message="文件不存在")

        md_content = state['md_content']

        image_dir = md_path_obj.parent / "images"

        return md_content, md_path_obj, image_dir

    def _step_2_scan_images(self, md_content, images_dir):
        target_images = []
        # 扫描图片，获取文件名
        for images_file in os.listdir(images_dir):
            #去文件后缀
            file_ext=os.path.splitext(images_file)[1].lower()
            if file_ext not in self.config.image_extensions:
                self.logger.warning(f"该图片格式不支持，已跳过{images_file}")
                continue

            #拼接路径
            images_path=images_dir / images_file

            #查找图片在MD中的引用上下文
            context=self._find_images_in_md(md_content,images_file)

            target_images.append((images_file, images_path, context))

        return target_images

    def _find_images_in_md(self, md_content:str, images_file:str,context_len:int=100):
        """
        查找MD内容中指定图片的所有引用位置，并返回每个位置的上下文文本
        :param md_content: MD文件完整内容
        :param image_file: 图片文件名（含后缀）
        :param context_len: 上下文截取长度，默认前后各100字符
        :return: 每个图片的(上文, 下文)元组，无匹配则返回None
        """

        # 1、定义正则表达式
        # ![描述](images/文件名.扩展名)
        # r"字符串"：不要将其中的特殊符号进行转义
        # re.escape 转义图片文件名中的特殊字符，避免正则语法错误
        # .* 贪婪匹配 .*? 非贪婪匹配
        pattern = re.compile(r"!\[.*?\]\(.*?" + re.escape(images_file) + r".*?\)")

        # 2、找到1个匹配项即返回
        match=pattern.search(md_content)
        if not match:
            return None

        # 3、截取匹配位置的上文和下文（防止索引越界）
        start,end=match.span()
        pre_text=md_content[max(0,start-context_len):start]
        post_text=md_content[end:min(len(md_content),end+context_len)]

        # 4、返回上下文元组
        return pre_text, post_text

    def _step_3_generate_summaries(self, doc_stem:str, target_images:list[tuple[str,str,tuple[str,str]]])->dict[str,str]:
        """
        步骤3：批量为待处理图片生成内容摘要，带API速率限制防止触发大模型限流
        :param doc_stem: 文件名,传给`_summarize_image`当做 prompt 辅助信息，告诉大模型这份图片来自哪个文档。
        :param target_images:文件名，文件路径，上下文
        :return:图片摘要字典，键：图片文件名，值：图片内容摘要
        """

        summaries = {}

        request_deque=deque()

        for img_file,img_path,context in target_images:
            #限制速率
            self._apply_api_rate_limit(request_deque, max_requests=10)
            #调用大模型生成图片摘要
            summaries[img_file]=self._summarize_image(img_path, root_folder=doc_stem, image_content=context)

        return summaries

    def _apply_api_rate_limit(self,requests_time:deque[float], max_requests:int,window_second:int=60)->None:
        current_time=time.time()

        #检查是否有到时间的时间戳
        while requests_time and current_time-requests_time[0]>=window_second:
            requests_time.popleft()

        #如果当前窗口的请求大于max_requests，就阻塞等待前面请求结束
        if len(requests_time)>=max_requests:
            sleep_duration=window_second-(current_time-requests_time[0])
            if sleep_duration>0:
                logging.getLogger().info(
                    f"触发API速率限制，窗口{window_second}秒内最多{max_requests}次，需等待：{sleep_duration:.2f} 秒")
                time.sleep(sleep_duration)

            #继续更新窗口
            while requests_time and current_time - requests_time[0] >= window_second:
                requests_time.popleft()

        #添加请求到窗口
        requests_time.append(current_time)
        logging.getLogger().info(f"API请求时间戳已记录，当前{window_second}秒窗口内请求数：{len(requests_time)}")
    def _summarize_image(self,img_path:str, root_folder:str, image_content:str)->str:
        """
        调用视觉模型获取摘要
        :param img_path:文件路径
        :param root_folder:文档所属文件夹名（提供更多上下文）。
        :param image_content:文档上下文
        :return:字典{文件名,文件摘要}
        """

        #读取图片
        with open(img_path,"rb") as img_file:
            base64_image=base64.b64encode(img_file.read()).decode("utf-8")

        #初始化视觉模型
        try:
            chat_model=ChatOpenAI(
                model=llm_config.llm_model,
                api_key=llm_config.llm_api_key,
                base_url=llm_config.llm_base_url,
                temperature=llm_config.llm_temperature
            )
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": f"""这是"{root_folder}"文件中的一张图片，图片上文部分为"{image_content[0]}"，下文部分为"{image_content[1]}"，请用中文简要总结这张图片的内容，用于 Markdown 图片标题。"""
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}"
                            }
                        }
                    ]
                }
            ]
            response = chat_model.invoke(messages)
            return response.content.strip().replace("\n", "")

        except Exception as e:
            self.logger.error(f"图像总结失败：{img_path}, 错误{e}")
            return "图片描述"

    def _step_4_upload_and_replace(self,doc_stem:str, target_images:list[tuple[str,str,tuple[str,str]]],
                                   summaries:dict[str,str],md_content:str)->str:
        """
        步骤 4: 上传图片并合并信息，然后替换 Markdown 中的内容。
         流程：
        1. 确定 MinIO 上的上传目录（按文档名隔离）。
        2. 清理该目录下的旧数据。
        3. 批量上传图片。
        4. 合并“图片摘要”和“图片URL”。
        5. 替换 Markdown 文本中的图片引用。
        :param doc_stem: 文档文件名（不含后缀），作为MinIO上传子目录名（按文档隔离）
        :param target_images: 待处理图片列表，元素为(图片文件名, 图片完整路径, 图片上下文)
        :param summaries: 图片摘要字典，键：图片文件名，值：内容摘要
        :param md_content: 原始MD文件内容
        :return: 图片引用替换后的新MD内容
        """
        #获取客户端
        minio_client=get_minio_client()

        #构造Minio目录
        minio_img_dir=minio_config.img_dir
        upload_dir=f"{minio_img_dir}/{doc_stem}".replace(" ","")

        #清理旧目录
        self._clean_minio_directory(minio_client, upload_dir)

        #上传图片，获取映射url
        urls = self._upload_images_batch(minio_client, upload_dir, target_images)

        #将图片摘要和url进行合并
        image_info = self._merge_summary_and_url(summaries, urls)

        #将原md本地引用替换Minio远程引用
        md_content = self._process_md_file(md_content, image_info)

        return md_content

    def _clean_minio_directory(self,minio_client: Minio, prefix: str)->None:
        """
        幂等性清理：上传前先删除 MinIO 中指定目录下的旧文件。
        防止重名文件导致的内容混淆或垃圾堆积。
        :param minio_client: 初始化完成的MinIO客户端对象
        :param prefix: MinIO目录前缀（要清理的目录路径）
        """

        try:
            objects_to_delete = minio_client.list_objects(minio_config.bucket_name, prefix=prefix, recursive=True)
            # 构造删除列表
            delete_list = [DeleteObject(obj.object_name) for obj in objects_to_delete]
            if delete_list:
                errors = minio_client.remove_objects(minio_config.bucket_name, delete_list)
                for error in errors:
                    self.logger.error(f"删除失败：{error}")
        except Exception as e:
            self.logger.error(f"清理minio目录失败：{e}")

    def _upload_images_batch(self,minio_client: Minio,upload_dir:str,target_images:list[tuple[str,str,tuple[str,str]]])->dict:
        """
        批量上传待处理图片至MinIO，返回图片文件名与访问URL的映射关系
        :param minio_client: 初始化完成的MinIO客户端对象
        :param upload_dir: MinIO上传根目录
        :param target_images: 待处理图片列表，元素为(图片文件名, 图片完整路径, 图片上下文)
        :return: 图片URL字典，键：图片文件名，值：MinIO访问URL
        """

        urls = {}
        for img_file,img_path,_ in target_images:
            obj_name=f"{upload_dir}/{img_file}"
            urls[img_file] = self._upload_to_minio(minio_client, img_path, obj_name)

        return urls

    def _upload_to_minio(self,minio_client: Minio,local_path:str,obj_name:str)->str:
        """
        将单张本地图片上传至MinIO对象存储，并返回公网可访问URL
        :param minio_client: 初始化完成的MinIO客户端对象
        :param local_path: 图片本地完整路径
        :param object_name: MinIO中要存储的对象名称
        :return: 图片MinIO访问URL（上传失败返回None）
        """

        try:
            minio_client.fput_object(
                bucket_name=minio_config.bucket_name,
                object_name=obj_name,
                file_path=local_path,
                content_type=f"image/{os.path.splitext(local_path)[1][1:].lower()}"
            )

            # 构造MinIO基础访问URL
            base_url = f"http://{minio_config.endpoint}/{minio_config.bucket_name}"

            return f"{base_url}/{obj_name}"

        except Exception as e:
            self.logger.error(f"图片上传MinIO失败：{local_path}，错误信息：{str(e)}")

    def _merge_summary_and_url(self, summaries: dict[str, str], urls: dict[str, str]) -> dict[str, tuple[str, str]]:
        """
        合并图片摘要字典和URL字典，过滤掉上传失败无URL的图片
        :param summaries: 图片摘要字典，键：图片文件名，值：内容摘要
        :param urls: 图片URL字典，键：图片文件名，值：MinIO访问URL
        :return: 合并后的图片信息字典，键：图片文件名，值：(摘要, URL)元组
        """

        image_info={}

        for image_file,summary in summaries.items():
            if url:=urls.get(image_file):
                image_info[image_file]=(summary,url)
        return image_info

    def _process_md_file(self, md_content: str, image_info: dict[str, tuple[str, str]]) -> str:
        """
        核心功能：替换MD内容中的本地图片引用为MinIO远程引用
        替换规则：![原描述](本地路径) → ![图片摘要](MinIO访问URL)
        :param md_content: 原始MD文件内容
        :param image_info: 合并后的图片信息字典，键：图片文件名，值：(摘要, URL)
        :return: 替换后的新MD内容
        """

        # 遍历 image_info 字典的每一项：key=图片文件名，value=(摘要, 新URL)
        for image_file, (summary, new_url) in image_info.items():
            # 正则匹配MD图片标签，忽略大小写
            # 正则规则：![任意描述](任意路径+图片文件名+任意后缀)
            # re.escape: 转义图片文件名中的特殊字符，避免正则语法错误
            pattern = re.compile(r"!\[.*?\]\(.*?" + re.escape(image_file) + r".*?\)")

            # 替换匹配内容：使用新摘要作为图片描述，新URL作为图片路径
            # pattern.sub(替换规则, 待替换文本)
            # md_content = ..., 替换后原地更新
            md_content = pattern.sub(lambda m: f"![{summary}]({new_url})", md_content)

        self.logger.info(f"MD文件图片引用替换完成，共替换{len(image_info)}处图片引用")

        return md_content

    def _step_5_backup_new_md_file(self, origin_md_path: str, md_content: str) -> str:
        """
        步骤5：将处理后的MD内容保存为新文件（原文件不变，避免数据丢失）
        新文件命名规则：原文件名 + _new.md（如test.md → test_new.md）
        :param origin_md_path: 原始MD文件完整路径
        :param md_content: 处理后的新MD内容
        :return: 新MD文件的完整路径
        """
        # 构造新文件路径：替换原后缀为 _new.md
        new_md_file_name = os.path.splitext(origin_md_path)[0] + "_new.md"

        # 写入新MD内容（覆盖写入，若文件已存在则更新）
        with open(new_md_file_name, "w", encoding="utf-8") as f:
            f.write(md_content)

        self.logger.info(f"处理后MD文件已保存，新文件路径：{new_md_file_name}")

        return new_md_file_name

if __name__=="__main__":
    setup_logging()
    import json

    md_file_path = r"D:\python project\pyGit\knowledge_base\output\H3C LA2608室内无线网关 用户手册-6W100-整本手册\auto\H3C LA2608室内无线网关 用户手册-6W100-整本手册.md"

    # 手动读取md文件内容
    with open(md_file_path, "r", encoding="utf-8") as f:
        real_md_content = f.read()

    init_state={
        "md_path": md_file_path,
        "md_content": real_md_content
    }
    node=NodeMDImg()
    result=node(init_state)
    dumps = json.dumps(result, ensure_ascii=False)
    print(dumps)

