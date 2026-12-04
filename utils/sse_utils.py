"""
SSE（Server-Sent Events）工具

- 为每个会话维护一条消息队列
- 业务代码通过 push_to_session 推送事件
- sse_generator 消费队列并输出符合 SSE 协议的数据

推送事件类型：
    ready    : 连接握手成功
    progress : 节点进度 {"done_list": [...], "running_list": [...]}
    delta    : 流式增量文本 {"text": "..."}
    final    : 最终答案 {"answer": "...", "status": "completed", "image_urls": [...]}
    error    : 异常 {"error": "..."}

线程模型说明：
    LangGraph 节点运行在 FastAPI 的同步后台任务（线程池）中，
    而 asyncio.Queue 只能在所属事件循环内安全操作。
    因此队列创建时记录所属事件循环，跨线程推送时用
    loop.call_soon_threadsafe 投递，避免「消息入队但消费者不被唤醒」。
"""
import asyncio
import json
from enum import Enum
from typing import Dict, Optional

# 设置一个全局队列变量
_session_queue_map: Dict[str, asyncio.Queue] = {}
# 队列所属事件循环，用于跨线程安全投递
_session_loop_map: Dict[str, asyncio.AbstractEventLoop] = {}


class SSEEvent(str, Enum):
    READY = "ready"
    PROGRESS = "progress"
    DELTA = "delta"
    FINAL = "final"
    ERROR = "error"


def create_sse_queue(session_id: str):
    """
    为会话创建专属SSE消息队列
    :param session_id: 会话id
    """
    if session_id not in _session_queue_map:
        _session_queue_map[session_id] = asyncio.Queue()
        try:
            _session_loop_map[session_id] = asyncio.get_running_loop()
        except RuntimeError:
            # 无运行中的事件循环（如在纯同步上下文调用），退化为直接入队
            _session_loop_map.pop(session_id, None)


def remove_sse_queue(session_id: str):
    """
    会话结束后移除队列，避免内存泄漏
    :param session_id: 会话id
    """
    _session_queue_map.pop(session_id, None)
    _session_loop_map.pop(session_id, None)


def push_to_session(session_id: str, event_name: str, payload: dict):
    """
    为会话推送SSE消息（同步方法，可在同步节点/线程池任务中安全调用）
    :param session_id: 会话id
    :param event_name: 事件名称
    :param payload: 事件携带数据
    """
    queue = _session_queue_map.get(session_id)
    if queue is None:
        # 非流式会话或已结束的会话没有队列，直接忽略
        return

    item = {
        "event": event_name.value if isinstance(event_name, SSEEvent) else event_name,
        "payload": payload,
    }

    owner_loop = _session_loop_map.get(session_id)
    if owner_loop is None:
        queue.put_nowait(item)
        return

    try:
        current_loop: Optional[asyncio.AbstractEventLoop] = asyncio.get_running_loop()
    except RuntimeError:
        current_loop = None

    if current_loop is owner_loop:
        queue.put_nowait(item)
    elif owner_loop.is_running():
        # 跨线程：交由所属事件循环投递，保证等待中的消费者被唤醒
        owner_loop.call_soon_threadsafe(queue.put_nowait, item)
    else:
        queue.put_nowait(item)


async def sse_generator(session_id: str, request):
    """
    SSE生成器，供StreamingResponse使用
    :param session_id: 会话id
    :param request: fastapi的Request对象，用于检测客户端是否断开
    :yield: sse协议字节文本
    """
    queue = _session_queue_map.get(session_id)
    if queue is None:
        return

    # 握手：推送ready事件，表示SSE连接建立成功
    yield f"event: {SSEEvent.READY.value}\n"
    yield f"data: {json.dumps({}, ensure_ascii=False)}\n\n"

    try:
        while True:
            # 客户端浏览器断开，直接退出循环，结束流
            if await request.is_disconnected():
                break

            try:
                # 等待队列消息，设置超时，避免永久卡死
                item = await asyncio.wait_for(queue.get(), timeout=30.0)
            except asyncio.TimeoutError:
                # 超时，发送SSE心跳，防止代理断开长连接
                yield ": heartbeat\n\n"
                continue

            event = item["event"]
            payload = item["payload"]
            payload_json = json.dumps(payload, ensure_ascii=False, default=str)

            # SSE标准格式：event:xxx 换行，data:json 两个换行结束一条消息
            yield f"event: {event}\n"
            yield f"data: {payload_json}\n\n"

            # 终态事件后主动收尾，避免流悬挂
            if event in (SSEEvent.FINAL.value, SSEEvent.ERROR.value):
                break
    finally:
        # 会话结束：释放队列与任务状态，避免内存持续增长
        remove_sse_queue(session_id)
        try:
            from utils.task_utils import clear_task
            clear_task(session_id)
        except Exception:
            pass
