"""
任务状态管理（内存版）

维护每个会话/任务的执行状态与节点进度，并在开启流式输出时
自动通过 SSE 推送 progress 事件，实现前后端进度同步。
"""
from typing import Any, Dict, List

from utils.sse_utils import SSEEvent, push_to_session

# 定义状态
TASK_STATUS_PENDING = "pending"  # 待定
TASK_STATUS_PROCESSING = "processing"  # 进行
TASK_STATUS_COMPLETED = "completed"  # 完成
TASK_STATUS_FAILED = "failed"  # 失败

#####内部存储#####
_task_status_map: Dict[str, str] = {}  # 任务整体状态
_task_processing_nodes: Dict[str, List[str]] = {}  # 进行中列表
_task_completed_nodes: Dict[str, List[str]] = {}  # 已完成列表
_task_result_map: Dict[str, Dict[str, Any]] = {}  # 保存任务结果


def _push_progress(task_id: str, is_stream: bool):
    """
    任务进度变化时，若为流式会话则推送 progress 事件
    :param task_id: 会话/任务id
    :param is_stream: 是否流式输出
    """
    if not is_stream:
        return
    push_to_session(
        task_id,
        SSEEvent.PROGRESS,
        {
            "done_list": get_done_task_list(task_id),
            "running_list": get_running_task_list(task_id),
        },
    )


#####写#####
#添加运行任务
def add_running_task(task_id: str, node_name: str, is_stream: bool = False):
    if task_id not in _task_processing_nodes:
        _task_processing_nodes[task_id] = []
    if node_name not in _task_processing_nodes[task_id]:
        _task_processing_nodes[task_id].append(node_name)
    _push_progress(task_id, is_stream)


#添加已完成的任务
def add_done_task(task_id: str, node_name: str, is_stream: bool = False):
    if task_id not in _task_completed_nodes:
        _task_completed_nodes[task_id] = []
    if node_name not in _task_completed_nodes[task_id]:
        _task_completed_nodes[task_id].append(node_name)

    if task_id in _task_processing_nodes:
        if node_name in _task_processing_nodes[task_id]:
            _task_processing_nodes[task_id].remove(node_name)
    _push_progress(task_id, is_stream)


#更新任务状态
def update_task_status(task_id: str, status: str, is_stream: bool = False):
    _task_status_map[task_id] = status
    _push_progress(task_id, is_stream)


#保存任务结果
def set_task_result(task_id: str, key: str, value: Any):
    if task_id not in _task_result_map:
        _task_result_map[task_id] = {}
    _task_result_map[task_id][key] = value


#####读#####
#获取任务状态
def get_task_status(task_id: str) -> str:
    return _task_status_map.get(task_id, TASK_STATUS_PENDING)


#获取已完成节点列表
def get_done_task_list(task_id: str) -> List[str]:
    return _task_completed_nodes.get(task_id, [])


#获取正在运行节点列表
def get_running_task_list(task_id: str) -> List[str]:
    return _task_processing_nodes.get(task_id, [])


#读取保存的任务结果
def get_task_result(task_id: str, key: str, default: Any = None) -> Any:
    task_data = _task_result_map.get(task_id, {})
    return task_data.get(key, default)


#清空任务相关状态（任务结束后可调用，避免内存持续增长）
def clear_task(task_id: str):
    _task_status_map.pop(task_id, None)
    _task_processing_nodes.pop(task_id, None)
    _task_completed_nodes.pop(task_id, None)
    _task_result_map.pop(task_id, None)
