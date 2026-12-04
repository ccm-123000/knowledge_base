from agents.mcp import MCPServerSse, MCPServerStreamableHttp

from config import bailian_mcp_config
from processor.query_processor.base import NodeBase
from processor.query_processor.state import QueryGraphState
from tool.logger import logger
import asyncio
import json
class NodeWebSearchMcp(NodeBase):
    """
    节点功能，调用外部搜索引擎补充信息
    """

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_web_search_mcp"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        通过外部引擎进行搜索
        :param state: 问题
        :return: 包含标题，链接，内容
        """

        # TODO
        logger.info(f"【{self.name}】节点逻辑")

        query = state.get("rewritten_query") or state.get("original_query")
        docs = []
        if query:
            result = asyncio.run(self._mcp_call(query))
            if result:
                #格式化输出
                pages = json.loads(result.content[0].text).get("pages") or []

                for page in pages:
                    snippet = (page.get("snippet") or "").strip()
                    url = (page.get("url") or "").strip()
                    title = (page.get("title") or "").strip()
                    if not snippet:
                        continue
                    docs.append({"title": title, "url": url, "snippet": snippet})

                logger.info(f"MCP 搜索结果: {len(docs)} 条")

        if docs:
            return {"web_search_docs": docs}
        return {}

    async def _mcp_call(self, query):
        url = bailian_mcp_config.mcp_base_url
        # 端点以 /sse 结尾时说明是 SSE 传输，必须用 MCPServerSse，
        # 否则用 StreamableHTTP 会因协议不匹配而握手失败
        client_cls = (
            MCPServerSse if str(url).rstrip("/").endswith("/sse")
            else MCPServerStreamableHttp
        )
        search_mcp = client_cls(
            name="search_mcp",
            params={
                "url":bailian_mcp_config.mcp_base_url,
                "headers": {"Authorization": f"Bearer {bailian_mcp_config.api_key}"},
                "timeout": 10
            },
        cache_tools_list = True,
        max_retry_attempts = 3,
        )

        try:
            await search_mcp.connect()
            result = await search_mcp.call_tool(
                tool_name="bailian_web_search",
                arguments={"query": query, "count": 5},
            )
            return result
        finally:
            await search_mcp.cleanup()
