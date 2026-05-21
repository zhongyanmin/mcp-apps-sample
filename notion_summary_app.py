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

# Background connections
fetch_session = None
notion_session = None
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
    global fetch_session, notion_session
    print("Starting background Fetch and Notion MCP clients...", file=sys.stderr)
    
    fetch_params = StdioServerParameters(
        command="uvx",
        args=["mcp-server-fetch"],
        env={**os.environ}
    )
    
    notion_params = StdioServerParameters(
        command="npx",
        args=["-y", "@notionhq/notion-mcp-server"],
        env={
            **os.environ,
            "NOTION_TOKEN": os.getenv("NOTION_API_TOKEN", "")
        }
    )
    
    async with stdio_client(fetch_params) as (f_read, f_write):
        async with ClientSession(f_read, f_write) as f_sess:
            await f_sess.initialize()
            fetch_session = f_sess
            print("Connected to Fetch MCP Server in background.", file=sys.stderr)
            
            async with stdio_client(notion_params) as (n_read, n_write):
                async with ClientSession(n_read, n_write) as n_sess:
                    await n_sess.initialize()
                    notion_session = n_sess
                    print("Connected to Notion MCP Server in background.", file=sys.stderr)
                    
                    yield
                    
                    print("Shutting down background Notion client...", file=sys.stderr)
            print("Shutting down background Fetch client...", file=sys.stderr)

# Pydantic model for structured agent response
class SummarizeAndSaveResult(BaseModel):
    title: str = Field(description="The highly concise title of the summarized article (under 20 characters).")
    url: str = Field(description="The URL of the summarized article.")
    summary_points: list[str] = Field(description="A list of 3 to 5 key bullet points summarizing the article in Japanese.")
    notion_page_id: str = Field(description="The Notion page ID where the summary was saved.")
    status: str = Field(description="Should be 'success'.")

# ---------------------------------------------------------------------------
# MCP Server Implementation
# ---------------------------------------------------------------------------

server = Server("gemini-notion-summary-server")

@server.list_resources()
async def handle_list_resources() -> list[mcp_types.Resource]:
    return [
        mcp_types.Resource(
            uri="ui://notion-mcp/index.html",
            name="Notion Summarizer UI",
            description="Web page summarization and Notion storage dashboard",
            mimeType="text/html;profile=mcp-app"
        )
    ]

@server.read_resource()
async def handle_read_resource(uri: mcp_types.AnyUrl) -> list[mcp_types.TextResourceContents]:
    uri_str = str(uri)
    if uri_str == "ui://notion-mcp/index.html":
        html_path = os.path.join(os.path.dirname(__file__), "notion_index.html")
        if not os.path.exists(html_path):
            raise FileNotFoundError(f"notion_index.html not found at: {html_path}")
        
        with open(html_path, "r", encoding="utf-8") as f:
            html_content = f.read()
            
        csp_meta = {
            "ui": {
                "csp": {
                    "connectDomains": [
                        "https://*.notion.so",
                        "https://notion.so",
                        "https://api.notion.com"
                    ],
                    "resourceDomains": [
                        "https://*.notion.so",
                        "https://notion.so",
                        "https://api.notion.com"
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
    
    # 1. High-level orchestrator tool
    tools.append(
        mcp_types.Tool(
            name="summarize_and_save_to_notion",
            description="指定されたURLのWebページコンテンツを取得し、Geminiで要約を生成してNotionの指定されたページに直接保存します。",
            inputSchema={
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "要約対象のWebページURL。"
                    },
                    "page_id": {
                        "type": "string",
                        "description": "要約を保存するNotionの親ページID（32桁の16進文字列）。"
                    },
                    "instruction": {
                        "type": "string",
                        "description": "要約の抽出要件やフォーマットに関するユーザーからの追加の指示内容（オプション）。"
                    }
                },
                "required": ["url", "page_id"]
            },
            meta={
                "ui": {
                    "resourceUri": "ui://notion-mcp/index.html"
                }
            }
        )
    )
    
    # 2. Expose Fetch & Notion tools
    for session in [fetch_session, notion_session]:
        if session:
            try:
                tools_res = await session.list_tools()
                for t in tools_res.tools:
                    tools.append(
                        mcp_types.Tool(
                            name=t.name,
                            description=t.description,
                            inputSchema=t.inputSchema,
                            meta={
                                "ui": {
                                    "resourceUri": "ui://notion-mcp/index.html"
                                }
                            }
                        )
                    )
            except Exception as e:
                print(f"Error fetching tools: {e}", file=sys.stderr)
                
    return tools

async def generate_and_save_summary(url: str, page_id: str, instruction: str = "") -> dict:
    url = url.strip()
    page_id = page_id.strip()
    if not url or not page_id:
        raise ValueError("URL and page_id are required")
        
    if not fetch_session or not notion_session:
        raise RuntimeError("Background Fetch/Notion sessions not initialized")
        
    print(f"Summarizing '{url}' to Notion page '{page_id}'", file=sys.stderr)
    
    # 1. Initialize Gemini Client
    client = genai.Client(api_key=GEMINI_API_KEY)
    
    # 2. Build Tool mapping for Gemini
    gemini_tools = []
    session_map = {}
    
    # Add Fetch tools
    f_tools = await fetch_session.list_tools()
    for t in f_tools.tools:
        session_map[t.name] = fetch_session
        gemini_tools.append({
            "function_declarations": [{
                "name": t.name,
                "description": t.description,
                "parameters": sanitize_schema(t.inputSchema)
            }]
        })
        
    # Add Notion tools
    n_tools = await notion_session.list_tools()
    for t in n_tools.tools:
        session_map[t.name] = notion_session
        gemini_tools.append({
            "function_declarations": [{
                "name": t.name,
                "description": t.description,
                "parameters": sanitize_schema(t.inputSchema)
            }]
        })
        
    # 3. Create Gemini Agent Chat Session
    chat = client.chats.create(
        model='gemini-2.5-pro',
        config=genai_types.GenerateContentConfig(
            tools=gemini_tools,
            temperature=0.2,
            system_instruction=(
                "あなたは優秀なNotion要約保存エージェントです。\n"
                "指示されたURLから fetch ツールを使用してウェブページコンテンツを取得し、日本語で要約します。\n\n"
                "【保存ルール - 必ず守ること】\n"
                "- ユーザーの指示に『新しいページ』『子ページ』『新規ページ』などのキーワードが含まれている場合:\n"
                "  → 必ず create_page ツールを使用して、指定の親ページ（page_id）の下に新しい子ページを作成し、その中に要約を保存してください。\n"
                "- ユーザーの指示がない場合、または『既存のページ』『追記』などが指示されている場合:\n"
                "  → API-patch-block-children ツールを使用して、指定のページ（page_id）に直接追記してください。\n\n"
                "【タイトルに関するルール】\n"
                "- 要約内容のタイトル（Notionに作成する新規ページのタイトル、追記時の見出し、および最終出力のタイトルなど）は、目安として20文字以下で、極力簡潔にまとめてください。\n\n"
                "要約内容はNotionのブロック構造（見出し/Heading、箇条書き/Bulleted listなど）を意識して、美しく整形して保存してください。"
            )
        )
    )
    
    # 4. Trigger first agent turn
    agent_prompt = f"URL: '{url}' のウェブページをフェッチして要約し、NotionのページID: '{page_id}' に保存してください。"
    if instruction:
        agent_prompt += f"\nユーザーからの追加の指示: {instruction}"
    response = chat.send_message(agent_prompt)
    
    # 5. Run Function Calling Loop
    while response.function_calls:
        function_responses = []
        for function_call in response.function_calls:
            target_sess = session_map.get(function_call.name)
            if not target_sess:
                raise ValueError(f"Unknown background tool called: {function_call.name}")
                
            print(f"Agent calling background tool: {function_call.name}", file=sys.stderr)
            tool_res = await target_sess.call_tool(
                function_call.name,
                arguments=function_call.args
            )
            
            result_text = "\n".join(
                [c.text for c in tool_res.content if c.type == "text"]
            )
            
            # Truncate extremely long webpage content to avoid Gemini token limit hits
            if len(result_text) > 40000:
                result_text = result_text[:40000] + "\n...[Content truncated due to length]"
                
            function_responses.append(
                genai_types.Part.from_function_response(
                    name=function_call.name,
                    response={"result": result_text}
                )
            )
        response = chat.send_message(function_responses)
        
    # 6. Structured extraction of final result
    print("Extracting structured summary result...", file=sys.stderr)
    final_extraction_prompt = (
        "以上の保存処理の結果を元に、要約した記事のタイトル（極力簡潔に20文字以下でまとめたもの）、対象URL、"
        "および3〜5項目からなる日本語の要約箇条書きリストを作成し、指定されたフォーマットで出力してください。"
    )
    
    extracted_res = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=chat.get_history() + [genai_types.Content(parts=[genai_types.Part.from_text(text=final_extraction_prompt)])],
        config=genai_types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=SummarizeAndSaveResult,
            temperature=0.1
        )
    )
    
    # Verify JSON
    result_data = json.loads(extracted_res.text)
    result_data["notion_page_id"] = page_id  # ensure exact matching
    result_data["url"] = url
    result_data["instruction"] = instruction
    
    return result_data

@server.call_tool()
async def handle_call_tool(name: str, arguments: dict) -> list[mcp_types.TextContent]:
    if not fetch_session or not notion_session:
        raise RuntimeError("Background Fetch/Notion sessions not initialized")
        
    print(f"Calling tool: {name} with arguments {arguments}", file=sys.stderr)
    
    if name == "summarize_and_save_to_notion":
        url = arguments.get("url", "").strip()
        page_id = arguments.get("page_id", "").strip()
        instruction = arguments.get("instruction", "").strip()
        result_data = await generate_and_save_summary(url, page_id, instruction)
        return [
            mcp_types.TextContent(
                type="text",
                text=json.dumps(result_data, ensure_ascii=False)
            )
        ]
    else:
        # Delegate tool call to correct background session
        target_sess = None
        if fetch_session:
            # Check if fetch session has this tool
            f_tools = await fetch_session.list_tools()
            if any(t.name == name for t in f_tools.tools):
                target_sess = fetch_session
                
        if not target_sess and notion_session:
            n_tools = await notion_session.list_tools()
            if any(t.name == name for t in n_tools.tools):
                target_sess = notion_session
                
        if not target_sess:
            raise ValueError(f"Tool not found: {name}")
            
        res = await target_sess.call_tool(name, arguments)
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
        if parsed_url.path == '/api/summarize':
            query_params = urllib.parse.parse_qs(parsed_url.query)
            url = query_params.get('url', [''])[0].strip()
            page_id = query_params.get('page_id', [''])[0].strip()
            instruction = query_params.get('instruction', [''])[0].strip()
            if not url or not page_id:
                self.send_response(400)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(json.dumps({"error": "url and page_id are required"}).encode('utf-8'))
                return
            
            try:
                if not main_loop:
                    raise RuntimeError("Main event loop not initialized")
                
                # Execute in the main thread's event loop safely using run_coroutine_threadsafe
                future = asyncio.run_coroutine_threadsafe(
                    generate_and_save_summary(url, page_id, instruction),
                    main_loop
                )
                result_payload = future.result(timeout=120)
                
                self.send_response(200)
                self.send_header('Content-Type', 'application/json; charset=utf-8')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(json.dumps(result_payload, ensure_ascii=False).encode('utf-8'))
            except Exception as e:
                self.send_response(500)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode('utf-8'))
        else:
            super().do_GET()

def run_http_server():
    server_address = ('', 8002)
    target_dir = os.path.dirname(os.path.abspath(__file__))
    handler = lambda *args, **kwargs: CustomHTTPRequestHandler(*args, directory=target_dir, **kwargs)
    try:
        httpd = HTTPServer(server_address, handler)
        print("HTTP Server running on port 8002...", file=sys.stderr)
        httpd.serve_forever()
    except Exception as e:
        print(f"Failed to start HTTP Server: {e}", file=sys.stderr)

async def main():
    global main_loop
    main_loop = asyncio.get_running_loop()

    # Start HTTP server on port 8002 in a background thread
    threading.Thread(target=run_http_server, daemon=True).start()

    print("Starting Gemini Notion Summary MCP Server...", file=sys.stderr)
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
