from datetime import time

import requests
import zipfile
from processor.import_processor.base import BaseNode, setup_logging
from processor.import_processor.exceptions import StateFieldError, FileProcessingError, PdfConversionError
from processor.import_processor.state import ImportGraphState
from config.mineru_config import MineruConfig, mineru_config
import logging
from pathlib import Path
import json
import time

class NodePDFToMD(BaseNode):
    """
    PDF 转 Markdown 节点：PDF结构化解析
    """

    name = "node_pdf_to_md"

    def process(self, state: ImportGraphState):
        """
        :param state: `pdf_path`、`file_dir`
        :return: `md_path`、`md_content`
        """
        logging.info(f"{self.name}正在执行")
        #1.准备参数: 获取 PDF 路径和输出目录。
        pdf_path_obj,output_dir_odj=self._step_1_validate_paths(state)

        #2.上传到MinerU服务器上
        zip_url=self._step_2_upload_and_poll(pdf_path_obj)
        #print(f"已经获得下载url{zip_url}")
        #3.下载解压到指定目录
        md_path=self._step_3_download_and_extract(zip_url,output_dir_odj,pdf_path_obj.stem)

        #4.打开指定文件
        with open(md_path,"r",encoding="utf-8") as md_file:
            md_content=md_file.read()

        #5.将内容传到全局变量
        state["md_content"] = md_content
        state["md_path"] = md_path
        return state

    def _step_1_validate_paths(self, state: ImportGraphState):
        #1.校验路径
        pdf_path=state.get("pdf_path")
        if not pdf_path :
            raise StateFieldError(field_name="pdf_path",expected_type=str)

        file_dir=state.get("file_dir")
        if not file_dir :
            raise StateFieldError(field_name="file_dir",expected_type=str)

        #2.封装路径
        pdf_path_obj=Path(pdf_path)
        file_dir_odj=Path(file_dir)

        #3.校验文档是否存在
        if not pdf_path_obj.exists():
            raise FileProcessingError(message=f"{pdf_path_obj}输入文档不存在")
        if not file_dir_odj.exists():
            raise FileProcessingError(message=f"{file_dir_odj}输出文档不存在")

        return pdf_path_obj,file_dir_odj

    def _step_2_upload_and_poll(self,pdf_path_obj):
        """
        步骤2：上传PDF至MinerU并轮询解析任务状态
        核心流程：获取上传链接 → 文件上传 → 任务轮询（直至完成/失败/超时）
        参数：pdf_path_obj-已校验的PDF Path对象
        返回：解析结果ZIP包下载链接full_zip_url
        异常：ConfigurationError(配置缺失)、PdfConversionError(请求/上传失败)、TimeoutError(任务超时)
        """

        # 1. 从MinerU服务器获取上传链接
        token =mineru_config.api_key
        url = f"{mineru_config.base_url}/file-urls/batch"

        header = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}"
        }

        data = {
            "files": [
                {"name": pdf_path_obj.name }
            ],
            "model_version": "vlm"
        }

        # 获取上传url和任务的batch_id
        response = requests.post(url,json=data,headers=header)

        # 对响应结果进行校验
        # 先校验http状态
        if response.status_code != 200:
            raise PdfConversionError(message=f"上传响应失败，当前状态码为{response.status_code},响应结果为{response}")

        # 校验业务码
        result = response.json()
        if result["code"] != 0:
            raise PdfConversionError(message=f"上传链接失败，响应内容为{result}")

        # 获取响应结果
        batch_id = result["data"]["batch_id"]#上传的id
        signed_url = result["data"]["file_urls"][0]#上传所需的链接

        # 2. 文件上传
        with open(pdf_path_obj,"rb") as f:
            result_upload=requests.put(signed_url,data=f)

            if result_upload.status_code != 200:
                raise PdfConversionError(message=f"文件上传失败，状态码{result_upload.status_code},响应结果{result_upload}")
            self.logger.info("文件上传成功")

        #3.批量轮询结果
        poll_url = f"{mineru_config.base_url}/extract-results/batch/{batch_id}"


        start_time = time.time()
        timeout_seconds = 600
        poll_interval = 3
        self.logger.info(f"【任务轮询】最大超时：{timeout_seconds}s，batch_id：{batch_id}")

        # 4. 根据batch_id轮询任务状态直到成功"done"
        while True:
            elapsed_time = time.time()-start_time
            if elapsed_time>timeout_seconds:
                raise TimeoutError(f"【任务轮询】超时！任务处理超{timeout_seconds}秒，batch_id：{batch_id}")
            # 发起轮询请求，短超时10秒，异常则重试
            try:
                res_poll = requests.get(url=poll_url, headers=header, timeout=10)
            except Exception as e:
                self.logger.warning(f"【任务轮询】网络请求异常，{poll_interval}秒后重试：{str(e)}，bactch_id：{batch_id}")
                time.sleep(poll_interval)
                continue

            if res_poll.status_code != 200:
                raise PdfConversionError(f"【任务轮询】HTTP请求失败，状态码：{res_poll.status_code}，响应内容：{res_poll}")
            poll_data = res_poll.json()
            if poll_data["code"] != 0:
                raise PdfConversionError(f"【任务轮询】业务错误，返回数据：{poll_data}")

            extract_results = poll_data["data"]["extract_result"]

            # 获取结果
            result_item = extract_results[0]#下载链接对象
            data_state = result_item["state"]#下载状态

            if data_state == "done":
                self.logger.info(f"【任务轮询】解析任务完成！总耗时{int(elapsed_time)}s，batch_id：{batch_id}")

                full_zip_url=result_item["full_zip_url"]
                self.logger.info(f"【任务轮询】返回ZIP包下载链接：{full_zip_url}，batch_id：{batch_id}")
                print(f"获得{full_zip_url}")
                return full_zip_url
            elif data_state == "failed":
                err_msg = result_item.get("err_msg", "未知错误，无具体信息")
                raise PdfConversionError(f"【任务轮询】解析任务失败！batch_id：{batch_id}，错误信息：{err_msg}")

            else:
                self.logger.info(
                    f"【任务轮询】处理中... 已耗时{int(elapsed_time)}s，状态：{data_state}， batch_id：{batch_id}")
                time.sleep(poll_interval)

    def _step_3_download_and_extract(self,zip_url,output_dir_obj,pdf_stem):
        """
        步骤3：下载MinerU解析结果ZIP包并解压，提取目标MD文件
       核心流程：下载ZIP → 清理旧目录并解压 → 查找MD文件 → 重命名统一为PDF同名
       参数：zip_url-ZIP包下载链接；output_dir_obj-输出目录Path；pdf_stem-PDF无后缀纯名称
       返回：最终MD文件的字符串格式绝对路径
       异常：RuntimeError(下载失败)
        :param zip_url:
        :param output_dir_odj:
        :param pdf_path_obj:
        :return:文件路径
        """
        self.logger.info(f"【ZIP下载】开始下载ZIP包：{zip_url} ...")

        #1.下载
        response =requests.get(zip_url)

        if response.status_code != 200:
            raise RuntimeError(f"【ZIP下载】ZIP包下载失败：状态码：{response.status_code}，响应结果：{response}")
        zip_save_path = output_dir_obj / f"{pdf_stem}_result.zip"

        # 拼接ZIP包保存路径并保存
        zip_save_path = output_dir_obj / f"{pdf_stem}_result.zip"
        with open(zip_save_path, "wb") as f:
            f.write(response.content)
        self.logger.info(f"【ZIP下载】ZIP包下载成功：保存路径：{zip_save_path}")

        #2.创建目录
        extract_target_dir=output_dir_obj / pdf_stem
        extract_target_dir.mkdir(parents=True, exist_ok=True)
        #3.解压
        self.logger.info(f"【ZIP解压】开始解压ZIP包：{output_dir_obj} ...")
        with zipfile.ZipFile(zip_save_path, "r") as zip_file_obj:
            zip_file_obj.extractall(extract_target_dir)#将内容解压到目标文件夹
        self.logger.info(f"【ZIP解压】ZIP解压完成，解压目录：{extract_target_dir}")
        #4.改名
        self.logger.info(f"【MD重命名】找到MinerU生成的full.md文件")
        target_md_file=extract_target_dir / "full.md"
        self.logger.info(f"【MD重命名】开始将full.md文件进行重命名")
        new_md_path = target_md_file.with_name(f"{pdf_stem}.md")
        target_md_file.rename(new_md_path)
        return str(new_md_path.absolute())

if __name__ == "__main__":
    setup_logging()

    init_state={
        "pdf_path":r"C:\Users\ASUS\Desktop\掌柜智库课件0525\2.资料\04-设备手册汇总\doc\H3C LA2608室内无线网关 用户手册-6W100-整本手册.pdf",
        "file_dir":r"D:\output"
    }
    node = NodePDFToMD()
    result = node(init_state)

    # 打印结果
    dumps = json.dumps(result, ensure_ascii=False, indent=4)
    print(dumps)



