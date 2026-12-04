"""回归测试：覆盖已修复的缺陷，不需要 MongoDB/Milvus/MinIO 等外部服务。

运行：python test/regression_test.py
"""
import asyncio
import inspect
import sys
import threading
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _stub_external_clients():
    """把外部客户端打桩，测试只校验代码逻辑，不依赖 Mongo/MinIO 实例。"""
    from unittest.mock import MagicMock

    import pymongo

    pymongo.MongoClient = MagicMock

    try:
        import minio

        minio.Minio = MagicMock
    except Exception:
        pass


_stub_external_clients()

PASSED = []
FAILED = []


def check(name):
    def deco(fn):
        try:
            fn()
            PASSED.append(name)
            print(f"  PASS  {name}")
        except Exception as exc:
            FAILED.append((name, exc))
            print(f"  FAIL  {name}: {exc}")
            traceback.print_exc()
        return fn

    return deco


# ---------------------------------------------------------------- 导入图路由
@check("导入图路由：PDF 分支")
def _():
    from processor.import_processor.main_graph import KBImportWorkflow
    from langgraph.constants import END

    assert KBImportWorkflow.route_after_entry({"is_pdf_read_enabled": True}) == "node_pdf_to_md"
    assert KBImportWorkflow.route_after_entry({"is_md_read_enabled": True}) == "node_md_img"
    assert KBImportWorkflow.route_after_entry({}) == END


@check("导入图状态字段与路由字段一致")
def _():
    from processor.import_processor.state import ImportGraphState, GRAPH_DEFAULT_STATE

    for field in ("is_pdf_read_enabled", "is_md_read_enabled"):
        assert field in ImportGraphState.__annotations__, field
        assert field in GRAPH_DEFAULT_STATE, field
    assert "is_node_pdf_to_md" not in ImportGraphState.__annotations__


# ---------------------------------------------------------------- 重排节点
@check("重排节点：合并两路来源、全量排序、断崖截断并写回 state")
def _():
    import processor.query_processor.nodes.f_node_rerank as rerank_mod

    rerank_mod.rerank_documents = lambda query, contents: [0.9, 0.85, 0.2, 0.8, 0.1]

    node = rerank_mod.NodeRerank()
    state = {
        "rewritten_query": "测试问题",
        "rrf_chunks": [
            {"title": "t1", "content": "c1", "chunk_id": 1},
            {"title": "t2", "content": "c2", "chunk_id": 2},
        ],
        "web_search_docs": [
            {"title": "w1", "url": "http://a", "snippet": "c3"},
            {"title": "w2", "url": "http://b", "snippet": "c4"},
        ],
    }
    result = node.process(state)

    merged = node._step_1_merge_multi_source_docs(state)
    assert len(merged) == 4, f"合并应包含全部 4 条，实际 {len(merged)}"
    assert {d["source"] for d in merged} == {"local", "web"}

    docs = result["reranked_docs"]
    assert docs, "reranked_docs 不应为空"
    assert [d["score"] for d in docs] == sorted([d["score"] for d in docs], reverse=True)
    # 0.9 与 0.85 差值 0.05，0.85->0.8 也是 0.05，断崖在 0.8->0.1 处
    assert len(docs) < 4, f"断崖检测应截断，实际保留 {len(docs)}"
    assert all(d.get("score") is not None for d in docs)


@check("重排节点：Rerank 不可用时降级而不抛异常")
def _():
    import processor.query_processor.nodes.f_node_rerank as rerank_mod

    def boom(query, contents):
        raise RuntimeError("服务不可用")

    rerank_mod.rerank_documents = boom
    node = rerank_mod.NodeRerank()
    state = {
        "rewritten_query": "q",
        "rrf_chunks": [{"title": "t", "content": "c", "chunk_id": 1}],
        "web_search_docs": [],
    }
    result = node.process(state)
    assert result["reranked_docs"], "降级后应保留原始文档"
    assert result["reranked_docs"][0]["content"] == "c"


@check("重排节点：空候选不报错")
def _():
    import processor.query_processor.nodes.f_node_rerank as rerank_mod

    node = rerank_mod.NodeRerank()
    result = node.process({"rewritten_query": "q"})
    assert result["reranked_docs"] == []


# ---------------------------------------------------------------- 首节点传参
@check("商品名确认节点：不再多传 self / 空商品名不触发 UnboundLocalError")
def _():
    from processor.query_processor.nodes import a_node_item_name_confirm as a_mod

    src = inspect.getsource(a_mod.NodeItemNameConfirm.process)
    for bad in ("_step_5_vectorize_and_query(self,", "_step_6_align_item_names(self,",
                "_step_7_check_confirmation(self,"):
        assert bad not in src, f"仍存在多传 self：{bad}"

    # 三个方法都只接受声明的参数个数
    assert len(inspect.signature(a_mod.NodeItemNameConfirm._step_5_vectorize_and_query).parameters) == 2
    assert len(inspect.signature(a_mod.NodeItemNameConfirm._step_6_align_item_names).parameters) == 2
    assert len(inspect.signature(a_mod.NodeItemNameConfirm._step_7_check_confirmation).parameters) == 4

    # 空对齐结果走「无商品」分支而不是抛异常
    obj = object.__new__(a_mod.NodeItemNameConfirm)
    out = a_mod.NodeItemNameConfirm._step_7_check_confirmation(
        obj, {}, {"confirmed_item_names": [], "options": []}, []
    )
    assert out["item_names"] == []
    assert out["answer"]


# ---------------------------------------------------------------- 导入节点
@check("商品名识别节点：切片缺 title 不报错、长度限制取自 config")
def _():
    from processor.import_processor.nodes.e_node_item_name_recognition import NodeItemNameRecognition

    node = NodeItemNameRecognition()
    context = node._step_2_build_context([{"content": "正文内容"}])
    assert "正文内容" in context
    assert "标题" in context  # 缺 title 时退化为空串，仍生成标题行
    assert len(context) <= node.config.item_name_chunk_size

    src = inspect.getsource(NodeItemNameRecognition._step_2_build_context)
    assert 'chunk["title",""]' not in src
    assert "self.item_name_chunk_size" not in src


@check("超长章节切分：返回全部子切片（return 已移出循环）")
def _():
    from processor.import_processor.nodes.d_node_document_split import NodeDocumentSplit

    node = NodeDocumentSplit()
    long_text = "这是一个测试句子。" * 400
    sections = node._split_long_section({"title": "章节", "content": long_text, "file_title": "f"})
    assert len(sections) > 1, f"超长章节应切成多片，实际 {len(sections)}"
    assert len({s["part"] for s in sections}) == len(sections)

    src = inspect.getsource(NodeDocumentSplit._split_long_section)
    assert "self.self" not in src


# ---------------------------------------------------------------- 检索参数
@check("向量检索节点：使用 ranker_weights 而非 ranker")
def _():
    base = ROOT / "processor/query_processor/nodes"
    for fname in ("b_node_search_embedding.py", "c_node_search_embedding_hyde.py"):
        src = (base / fname).read_text(encoding="utf-8")
        assert "ranker_weights=" in src, f"{fname} 未使用 ranker_weights"
        assert "ranker=(" not in src, f"{fname} 仍在使用 ranker="

    hyde = (base / "c_node_search_embedding_hyde.py").read_text(encoding="utf-8")
    assert 'embeddings.get("dense_ves")' not in hyde
    assert 'embeddings.get("dense")' in hyde


@check("联网检索节点：读取 rewritten_query/original_query")
def _():
    from processor.query_processor.nodes import d_node_web_search_mcp as d_mod

    src = inspect.getsource(d_mod.NodeWebSearchMcp.process)
    assert 'state.get("query")' not in src
    assert "rewritten_query" in src


@check("联网检索节点：按端点选择 SSE / StreamableHTTP 传输")
def _():
    from processor.query_processor.nodes import d_node_web_search_mcp as d_mod

    src = inspect.getsource(d_mod.NodeWebSearchMcp._mcp_call)
    assert "MCPServerSse" in src and "endswith(\"/sse\")" in src


# ---------------------------------------------------------------- SSE
@check("SSE：跨线程推送能唤醒消费者（原先会静默丢消息）")
def _():
    from utils.sse_utils import create_sse_queue, push_to_session, remove_sse_queue, SSEEvent

    async def run():
        create_sse_queue("sess-thread")
        received = []

        async def consumer():
            from utils import sse_utils as m

            item = await asyncio.wait_for(m._session_queue_map["sess-thread"].get(), timeout=3)
            received.append(item)

        task = asyncio.create_task(consumer())
        await asyncio.sleep(0.05)

        t = threading.Thread(
            target=push_to_session, args=("sess-thread", SSEEvent.DELTA, {"text": "你好"})
        )
        t.start()
        t.join()
        await task
        remove_sse_queue("sess-thread")
        return received

    received = asyncio.run(run())
    assert received and received[0]["payload"]["text"] == "你好"


# ---------------------------------------------------------------- 服务
@check("导入服务：/health 返回 200")
def _():
    from fastapi.testclient import TestClient
    from web.api.import_service import app

    resp = TestClient(app).get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


@check("查询服务：/health 返回 200")
def _():
    from fastapi.testclient import TestClient
    from web.api.query_service import app

    resp = TestClient(app).get("/health")
    assert resp.status_code == 200


@check("CORS：通配源不再与 credentials 共存")
def _():
    for mod in ("web.api.import_service", "web.api.query_service"):
        src = (ROOT / (mod.replace(".", "/") + ".py")).read_text(encoding="utf-8")
        assert "allow_credentials=True" not in src, f"{mod} 仍是通配源 + credentials"


@check("历史消息：按时间倒序取最近 N 条后转正序")
def _():
    src = (ROOT / "utils/mongo_history_utils.py").read_text(encoding="utf-8")
    assert "DESCENDING" in src and "messages.reverse()" in src


@check("流式查询：生成器被消费")
def _():
    src = (ROOT / "web/api/query_service.py").read_text(encoding="utf-8")
    assert "for _event in workflow.run(init_state, stream=True)" in src


@check("文件上传：文件名取 basename，防止路径穿越")
def _():
    src = (ROOT / "web/api/import_service.py").read_text(encoding="utf-8")
    assert "os.path.basename(file.filename" in src


if __name__ == "__main__":
    print(f"\n通过 {len(PASSED)} 项，失败 {len(FAILED)} 项")
    for name, exc in FAILED:
        print(f"  - {name}: {exc}")
    sys.exit(1 if FAILED else 0)
