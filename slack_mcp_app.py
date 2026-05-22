import os
import sys
import json
import asyncio
import contextlib
import urllib.parse
import threading
from http.server import SimpleHTTPRequestHandler, HTTPServer
from google import genai
from google.genai import types as genai_types
from pydantic import BaseModel, Field

from mcp.client.stdio import stdio_client, StdioServerParameters
from mcp.client.session import ClientSession
import mcp.types as mcp_types
from mcp.server import Server
from mcp.server.stdio import stdio_server

# ---------------------------------------------------------------------------
# Setup and Configuration
# ---------------------------------------------------------------------------

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Background Slack Connection Manager
slack_session = None
main_loop = None

def sanitize_schema(schema):
    """Gemini APIが対応しているJSON Schemaのフィールドのみを許可するホワイトリスト方式のクリーンアップ関数"""
    if isinstance(schema, dict):
        new_schema = {}
        ALLOWED_KEYS = ["type", "properties", "required", "items", "description", "enum", "format"]
        
        if any(k in schema for k in ["anyOf", "allOf", "oneOf"]):
            return {"type": "string", "description": schema.get("description", "")}
            
        for k, v in schema.items():
            if k == "$ref":
                new_schema["type"] = "object"
                continue
            if k == "properties" and isinstance(v, dict):
                new_schema["properties"] = {
                    param_name: sanitize_schema(param_schema)
                    for param_name, param_schema in v.items()
                }
                continue
            if k in ALLOWED_KEYS:
                new_schema[k] = sanitize_schema(v)
                
        if "properties" in new_schema and "type" not in new_schema:
            new_schema["type"] = "object"
            
        return new_schema
    elif isinstance(schema, list):
        return [sanitize_schema(x) for x in schema]
    else:
        return schema

@contextlib.asynccontextmanager
async def app_lifespan():
    global slack_session
    print("Starting background Slack MCP client...", file=sys.stderr)
    
    server_params = StdioServerParameters(
        command="npx",
        args=["-y", "@modelcontextprotocol/server-slack"],
        env={
            **os.environ,
            "SLACK_BOT_TOKEN": os.getenv("SLACK_BOT_TOKEN", ""),
            "SLACK_TEAM_ID": os.getenv("SLACK_TEAM_ID", ""),
        }
    )
    
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            slack_session = session
            print("Connected to Slack MCP Server in background.", file=sys.stderr)
            yield
            print("Shutting down background Slack MCP client...", file=sys.stderr)

# ---------------------------------------------------------------------------
# MCP Server Implementation
# ---------------------------------------------------------------------------

server = Server("gemini-slack-mcp-server")

@server.list_resources()
async def handle_list_resources() -> list[mcp_types.Resource]:
    return [
        mcp_types.Resource(
            uri="ui://slack-mcp/slack_index.html",
            name="Slack MCP App UI",
            description="Slack interactive channel and message dashboard",
            mimeType="text/html;profile=mcp-app"
        )
    ]

@server.read_resource()
async def handle_read_resource(uri: mcp_types.AnyUrl) -> list[mcp_types.TextResourceContents]:
    uri_str = str(uri)
    if uri_str == "ui://slack-mcp/slack_index.html":
        html_path = os.path.join(os.path.dirname(__file__), "slack_index.html")
        if not os.path.exists(html_path):
            raise FileNotFoundError(f"slack_index.html not found at: {html_path}")
        
        with open(html_path, "r", encoding="utf-8") as f:
            html_content = f.read()
            
        csp_meta = {
            "ui": {
                "csp": {
                    "connectDomains": [
                        "https://*.slack.com",
                        "https://slack.com"
                    ],
                    "resourceDomains": [
                        "https://*.slack.com",
                        "https://slack.com"
                    ]
                }
            }
        }
        
        return [
            mcp_types.TextResourceContents(
                uri=uri,
                mimeType="text/html;profile=mcp-app",
                text=html_content,
                meta=csp_meta
            )
        ]
    raise ValueError(f"Resource not found: {uri}")

@server.list_tools()
async def handle_list_tools() -> list[mcp_types.Tool]:
    tools = []
    
    # 1. Add our high-level Gemini Slack agent tool
    tools.append(
        mcp_types.Tool(
            name="slack_agent",
            description="ユーザーのあいまいな指示（例：最新メッセージを要約して、別のチャンネルへ投稿する等）に対して、Geminiが複数のSlackツールを組み合わせて自律的に処理を行います。",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Slack操作に対する指示文。"
                    }
                },
                "required": ["query"]
            },
            meta={
                "ui": {
                    "resourceUri": "ui://slack-mcp/slack_index.html"
                }
            }
        )
    )

    # 2. Add our specific slack_action tool for targeted channel interactions
    tools.append(
        mcp_types.Tool(
            name="slack_action",
            description="特定のSlackチャンネルIDに対して指定された指示（メッセージ取得や投稿など）を実行します。",
            inputSchema={
                "type": "object",
                "properties": {
                    "channel_id": {
                        "type": "string",
                        "description": "対象のSlackチャンネルID。"
                    },
                    "instruction": {
                        "type": "string",
                        "description": "実行する指示内容。"
                    }
                },
                "required": ["channel_id", "instruction"]
            },
            meta={
                "ui": {
                    "resourceUri": "ui://slack-mcp/slack_index.html"
                }
            }
        )
    )
    
    # 2. Add background Slack server tools, decorating them with UI meta
    if slack_session:
        try:
            tools_res = await slack_session.list_tools()
            for t in tools_res.tools:
                tools.append(
                    mcp_types.Tool(
                        name=t.name,
                        description=t.description,
                        inputSchema=t.inputSchema,
                        meta={
                            "ui": {
                                "resourceUri": "ui://slack-mcp/slack_index.html"
                            }
                        }
                    )
                )
        except Exception as e:
            print(f"Error fetching background Slack tools: {e}", file=sys.stderr)
            
    return tools

async def run_gemini_slack_agent(query: str) -> str:
    print(f"Running Gemini Slack Agent with query: '{query}'", file=sys.stderr)
    
    # Initialize Gemini Client
    client = genai.Client(api_key=GEMINI_API_KEY)
    
    # Load background tools for Gemini Function Calling
    gemini_tools = []
    tools_res = await slack_session.list_tools()
    for t in tools_res.tools:
        gemini_tools.append({
            "function_declarations": [
                {
                    "name": t.name,
                    "description": t.description,
                    "parameters": sanitize_schema(t.inputSchema)
                }
            ]
        })
        
    chat = client.chats.create(
        model='gemini-2.5-pro',
        config=genai_types.GenerateContentConfig(
            tools=gemini_tools,
            temperature=0.2,
            system_instruction=(
                "あなたはユーザーからの指示を忠実に実行するSlack APIエージェントです。ユーザーの指示（メッセージの検索・取得、投稿、要約など）を正確に解釈し、必要なツールのみを最小限呼び出してください。\n\n"
                "【厳守事項】\n"
                "1. ユーザーから明示的に指示された操作以外のことは絶対に実行しないでください。例えば、「メッセージを取得して」という指示に対して、Slack上で勝手に返信したり、リアクションを追加したりすることは固く禁じます。\n"
                "2. 取得したメッセージを回答として表示する際は、テキスト本文のみを抽出し、タイムスタンプやユーザーID、ボット名などのシステム的なメタデータは含めないでください。\n"
                "3. チャンネル名（例：「#random」）で指示された場合は、操作の直前に必ず`slack_list_channels`ツールで実際のチャンネルIDを特定し、そのIDを使用して操作を実行してください。\n"
                "4. 最終的な回答文は、実行結果の報告や取得したメッセージのみとしてください。「次に何をしますか？」や「他にお手伝いできることはありますか？」等の対話を促す質問、不要な挨拶は一切含めないでください。"
            )
        )
    )
    
    response = chat.send_message(query)
    
    while response.function_calls:
        function_responses = []
        for function_call in response.function_calls:
            print(f"Agent executing Slack tool: {function_call.name}", file=sys.stderr)
            tool_res = await slack_session.call_tool(
                function_call.name,
                arguments=function_call.args
            )
            result_text = "\n".join(
                [c.text for c in tool_res.content if c.type == "text"]
            )
            function_responses.append(
                genai_types.Part.from_function_response(
                    name=function_call.name,
                    response={"result": result_text}
                )
            )
        response = chat.send_message(function_responses)
        
    return response.text

@server.call_tool()
async def handle_call_tool(name: str, arguments: dict) -> list[mcp_types.TextContent]:
    if not slack_session:
        raise RuntimeError("Slack background server not connected")
        
    print(f"Calling tool: {name} with arguments {arguments}", file=sys.stderr)
    
    if name == "slack_agent":
        query = arguments.get("query", "").strip()
        if not query:
            raise ValueError("Query is required")
            
        result_text = await run_gemini_slack_agent(query)
        return [
            mcp_types.TextContent(
                type="text",
                text=result_text
            )
        ]
        
    elif name == "slack_action":
        channel_id = arguments.get("channel_id", "").strip()
        instruction = arguments.get("instruction", "").strip()
        if not channel_id or not instruction:
            raise ValueError("channel_id and instruction are required")
            
        query = f"SlackのチャンネルID '{channel_id}' に対して、次の指示を実行してください: {instruction}"
        result_text = await run_gemini_slack_agent(query)
        
        response_data = {
            "title": "Slackチャンネル - 指示実行完了",
            "channel_id": channel_id,
            "content": result_text
        }
        
        return [
            mcp_types.TextContent(
                type="text",
                text=json.dumps(response_data, ensure_ascii=False)
            )
        ]
        
    else:
        # Delegate tool call to background Slack server
        res = await slack_session.call_tool(name, arguments)
        content_list = []
        for c in res.content:
            if c.type == "text":
                content_list.append(
                    mcp_types.TextContent(
                        type="text",
                        text=c.text
                    )
                )
        return content_list

class CustomHTTPRequestHandler(SimpleHTTPRequestHandler):
    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        parsed_url = urllib.parse.urlparse(self.path)
        if parsed_url.path == '/api/channels':
            try:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                async def fetch_channels():
                    if not slack_session:
                        return {"error": "Slack background server not connected"}
                    res = await slack_session.call_tool("list_channels", {})
                    text_content = "\n".join([c.text for c in res.content if hasattr(c, 'text')])
                    return json.loads(text_content)
                
                result = loop.run_until_complete(fetch_channels())
                loop.close()
                
                self.send_response(200)
                self.send_header('Content-Type', 'application/json; charset=utf-8')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(json.dumps(result, ensure_ascii=False).encode('utf-8'))
            except Exception as e:
                self.send_response(500)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode('utf-8'))
                
        elif parsed_url.path == '/api/history':
            query_params = urllib.parse.parse_qs(parsed_url.query)
            channel_id = query_params.get('channelId', [''])[0].strip()
            if not channel_id:
                self.send_response(400)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(json.dumps({"error": "channelId is required"}).encode('utf-8'))
                return
                
            try:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                async def fetch_history():
                    if not slack_session:
                        return {"error": "Slack background server not connected"}
                    res = await slack_session.call_tool("get_channel_history", {"channelId": channel_id, "limit": "20"})
                    text_content = "\n".join([c.text for c in res.content if hasattr(c, 'text')])
                    return json.loads(text_content)
                
                result = loop.run_until_complete(fetch_history())
                loop.close()
                
                self.send_response(200)
                self.send_header('Content-Type', 'application/json; charset=utf-8')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(json.dumps(result, ensure_ascii=False).encode('utf-8'))
            except Exception as e:
                self.send_response(500)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode('utf-8'))
                
        elif parsed_url.path == '/api/post':
            query_params = urllib.parse.parse_qs(parsed_url.query)
            channel_id = query_params.get('channelId', [''])[0].strip()
            text = query_params.get('text', [''])[0].strip()
            if not channel_id or not text:
                self.send_response(400)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(json.dumps({"error": "channelId and text are required"}).encode('utf-8'))
                return
                
            try:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                async def post_msg():
                    if not slack_session:
                        return {"error": "Slack background server not connected"}
                    res = await slack_session.call_tool("post_message", {"channelId": channel_id, "text": text})
                    text_content = "\n".join([c.text for c in res.content if hasattr(c, 'text')])
                    try:
                        return json.loads(text_content)
                    except Exception:
                        return {"status": "success", "message": text_content}
                
                result = loop.run_until_complete(post_msg())
                loop.close()
                
                self.send_response(200)
                self.send_header('Content-Type', 'application/json; charset=utf-8')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(json.dumps(result, ensure_ascii=False).encode('utf-8'))
            except Exception as e:
                self.send_response(500)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode('utf-8'))

        elif parsed_url.path == '/api/slack-action':
            query_params = urllib.parse.parse_qs(parsed_url.query)
            channel_id = query_params.get('channel_id', [''])[0].strip()
            instruction = query_params.get('instruction', [''])[0].strip()
            if not channel_id or not instruction:
                self.send_response(400)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(json.dumps({"error": "channel_id and instruction are required"}).encode('utf-8'))
                return
                
            try:
                if not slack_session:
                    raise RuntimeError("Slack background server not connected")
                
                query = f"SlackのチャンネルID '{channel_id}' に対して、次の指示を実行してください: {instruction}"
                
                # Execute in the main thread's event loop safely using run_coroutine_threadsafe
                future = asyncio.run_coroutine_threadsafe(
                    run_gemini_slack_agent(query),
                    main_loop
                )
                result_text = future.result(timeout=60)
                
                result = {
                    "title": "Slackチャンネル - 指示実行完了",
                    "channel_id": channel_id,
                    "content": result_text
                }
                
                self.send_response(200)
                self.send_header('Content-Type', 'application/json; charset=utf-8')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(json.dumps(result, ensure_ascii=False).encode('utf-8'))
            except Exception as e:
                self.send_response(500)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode('utf-8'))
        else:
            super().do_GET()

def run_http_server():
    server_address = ('', 8001)
    target_dir = os.path.dirname(os.path.abspath(__file__))
    handler = lambda *args, **kwargs: CustomHTTPRequestHandler(*args, directory=target_dir, **kwargs)
    try:
        httpd = HTTPServer(server_address, handler)
        print("HTTP Server running on port 8001...", file=sys.stderr)
        httpd.serve_forever()
    except Exception as e:
        print(f"Failed to start HTTP Server: {e}", file=sys.stderr)

async def main():
    global main_loop
    main_loop = asyncio.get_running_loop()

    # Start HTTP server on port 8001 in a background thread
    threading.Thread(target=run_http_server, daemon=True).start()

    print("Starting Gemini Slack MCP Server...", file=sys.stderr)
    async with app_lifespan():
        async with stdio_server() as (read_stream, write_stream):
            await server.run(
                read_stream,
                write_stream,
                server.create_initialization_options()
            )

if __name__ == "__main__":
    if os.name == 'nt':
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    asyncio.run(main())
