"""
MCP Server：为Agent提供标准化工具接口
工具列表：
1. web_search       - DDGS联网搜索
2. get_paper_stats  - 获取已入库论文统计
3. calculate        - 数学计算
4. get_current_time - 获取当前时间
"""

import json
import datetime
import asyncio
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp import types

app = Server("paper-analysis-tools")


@app.list_tools()
async def list_tools() -> list[types.Tool]:
    return [
        types.Tool(
            name="web_search",
            description="联网搜索最新学术信息、论文、技术资料。知识库没有相关内容或需要最新信息时使用。",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "搜索关键词"
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "返回结果数量，默认3",
                        "default": 3
                    }
                },
                "required": ["query"]
            }
        ),
        types.Tool(
            name="get_paper_stats",
            description="获取已入库论文的统计信息，包括文字块和图表块数量",
            inputSchema={
                "type": "object",
                "properties": {
                    "paper_name": {
                        "type": "string",
                        "description": "论文文件名，不传则返回所有论文统计"
                    }
                },
                "required": []
            }
        ),
        types.Tool(
            name="calculate",
            description="执行数学计算，如论文指标计算、百分比换算、性能提升计算等",
            inputSchema={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "数学表达式，如 '(72.05 - 68.3) / 68.3 * 100'"
                    }
                },
                "required": ["expression"]
            }
        ),
        types.Tool(
            name="get_current_time",
            description="获取当前日期和时间",
            inputSchema={
                "type": "object",
                "properties": {},
                "required": []
            }
        )
    ]


@app.call_tool()
async def call_tool(
    name: str, arguments: dict
) -> list[types.TextContent]:
    if name == "web_search":
        return await _web_search(
            query=arguments.get("query", ""),
            max_results=arguments.get("max_results", 3)
        )
    elif name == "get_paper_stats":
        return await _get_paper_stats(
            paper_name=arguments.get("paper_name", None)
        )
    elif name == "calculate":
        return await _calculate(
            expression=arguments.get("expression", "")
        )
    elif name == "get_current_time":
        now = datetime.datetime.now()
        text = f"当前时间：{now.strftime('%Y年%m月%d日 %H:%M:%S')}"
        return [types.TextContent(type="text", text=text)]
    else:
        return [types.TextContent(
            type="text", text=f"未知工具：{name}"
        )]


async def _web_search(
    query: str, max_results: int = 3
) -> list[types.TextContent]:
    """DDGS联网搜索"""
    try:
        from ddgs import DDGS

        results = []
        with DDGS(timeout=10) as ddgs:
            search_results = list(ddgs.text(
                query, max_results=max_results
            ))

        for i, r in enumerate(search_results, 1):
            results.append(
                f"[结果{i}] {r.get('title', '无标题')}\n"
                f"来源：{r.get('href', '')}\n"
                f"摘要：{r.get('body', '')[:300]}"
            )

        if not results:
            return [types.TextContent(
                type="text",
                text=f"搜索'{query}'未找到结果"
            )]

        text = f"搜索：{query}\n\n" + "\n\n---\n\n".join(results)
        return [types.TextContent(type="text", text=text)]

    except Exception as e:
        return [types.TextContent(
            type="text",
            text=f"联网搜索暂时不可用（{str(e)[:80]}），已基于知识库内容分析"
        )]


async def _get_paper_stats(
    paper_name: str = None
) -> list[types.TextContent]:
    """获取论文入库统计"""
    try:
        import chromadb
        from config import CHROMA_PATH, COLLECTION_NAME

        chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
        collection = chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )

        if paper_name:
            results = collection.get(
                where={"source": {"$eq": paper_name}},
                include=["metadatas"]
            )
            text_count = sum(
                1 for m in results["metadatas"]
                if m.get("type") == "text"
            )
            image_count = sum(
                1 for m in results["metadatas"]
                if m.get("type") == "image"
            )
            text = (
                f"论文：{paper_name}\n"
                f"文字块：{text_count}个\n"
                f"图表块：{image_count}个\n"
                f"总计：{text_count + image_count}个"
            )
        else:
            all_results = collection.get(include=["metadatas"])
            if not all_results["metadatas"]:
                return [types.TextContent(
                    type="text",
                    text="当前知识库为空，暂无入库论文"
                )]

            sources = list(set(
                m["source"] for m in all_results["metadatas"]
            ))
            lines = [f"已入库论文共{len(sources)}篇："]
            for source in sorted(sources):
                tc = sum(
                    1 for m in all_results["metadatas"]
                    if m.get("source") == source
                    and m.get("type") == "text"
                )
                ic = sum(
                    1 for m in all_results["metadatas"]
                    if m.get("source") == source
                    and m.get("type") == "image"
                )
                lines.append(
                    f"  - {source}：文字{tc}块，图表{ic}块"
                )
            text = "\n".join(lines)

        return [types.TextContent(type="text", text=text)]

    except Exception as e:
        return [types.TextContent(
            type="text",
            text=f"获取统计失败：{str(e)}"
        )]


async def _calculate(
    expression: str
) -> list[types.TextContent]:
    """安全执行数学计算"""
    try:
        allowed = set('0123456789+-*/.() ')
        if not all(c in allowed for c in expression):
            return [types.TextContent(
                type="text",
                text="只支持基本数学运算（+、-、*、/、括号、小数点）"
            )]

        result = eval(expression)
        if isinstance(result, float):
            text = f"计算：{expression} = {result:.6f}"
        else:
            text = f"计算：{expression} = {result}"

        return [types.TextContent(type="text", text=text)]

    except ZeroDivisionError:
        return [types.TextContent(
            type="text", text="计算失败：除数不能为0"
        )]
    except Exception as e:
        return [types.TextContent(
            type="text", text=f"计算失败：{str(e)}"
        )]


async def main():
    async with stdio_server() as (read_stream, write_stream):
        await app.run(
            read_stream,
            write_stream,
            app.create_initialization_options()
        )


if __name__ == "__main__":
    asyncio.run(main())