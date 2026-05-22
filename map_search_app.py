import os
import re
import sys
import json
import asyncio
import time
import urllib.request
import urllib.parse
import threading
from http.server import SimpleHTTPRequestHandler, HTTPServer
from pydantic import BaseModel, Field
from google import genai
from google.genai import types as genai_types

import mcp.types as mcp_types
from mcp.server import Server
from mcp.server.stdio import stdio_server

# ---------------------------------------------------------------------------
# Setup and Configuration
# ---------------------------------------------------------------------------

def clean_japan_address(addr: str) -> str:
    if not addr:
        return ""
    # Normalize Zenkaku numbers and hyphens to Hankaku
    trans = str.maketrans("０１２３４５６７８９－ー−", "0123456789---")
    normalized = addr.translate(trans)
    # Extract prefix containing the main address part up to the street number
    match = re.search(r"^([^\d]+[\d\-]+)", normalized)
    if match:
        return match.group(1).strip()
    return normalized.strip()

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# OpenStreetMap Nominatim Rate Limiting
last_nominatim_request = 0.0
NOMINATIM_RATE_LIMIT_SEC = 1.1

async def geocode_with_nominatim(query_str: str) -> tuple[float, float] | None:
    global last_nominatim_request
    if not query_str:
        return None
    
    # Enforce Nominatim 1 request per second rate limit
    now = time.time()
    elapsed = now - last_nominatim_request
    if elapsed < NOMINATIM_RATE_LIMIT_SEC:
        await asyncio.sleep(NOMINATIM_RATE_LIMIT_SEC - elapsed)
    
    last_nominatim_request = time.time()
    
    params = urllib.parse.urlencode({
        "q": query_str,
        "format": "json",
        "limit": "1"
    })
    url = f"https://nominatim.openstreetmap.org/search?{params}"
    
    try:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "MCP-PythonMapSearch-Example/1.0 (https://github.com/modelcontextprotocol)"
            }
        )
        print(f"Geocoding with Nominatim: {url}", file=sys.stderr)
        # Execute blocking call in thread executor
        loop = asyncio.get_running_loop()
        response = await loop.run_in_executor(None, lambda: urllib.request.urlopen(req, timeout=10).read())
        data = json.loads(response.decode("utf-8"))
        if data:
            lat = float(data[0]["lat"])
            lon = float(data[0]["lon"])
            return lat, lon
    except Exception as e:
        print(f"Geocoding error for '{query_str}': {e}", file=sys.stderr)
    return None

# Pydantic model for individual place (kept for type reference)
class PlaceRecommendation(BaseModel):
    name: str = Field(description="Name of the recommended place in Japanese.")
    reason: str = Field(description="Detailed reason for recommendation in Japanese. Should explain features, atmosphere, and why it's worth visiting.")
    address: str = Field(description="The physical address of the place in Japan. Should start with prefecture name (都道府県). E.g., '東京都台東区上野3-27-3'.")
    area: str = Field(description="The general district or city area name of the place, e.g., '上野', '新宿', '京都東山区'.")
    category: str = Field(description="Category of the place in Japanese, e.g., '観光スポット', '飲食店', '図書館', '公園', '博物館', '神社仏閣'.")
    search_query: str = Field(description="A highly recognizable geographical landmark, station name, or official place name near or at this location in Japan (e.g. '上野公園', '京都国立博物館', '渋谷駅'). Should be something Nominatim OSM geocoder can resolve. Prefer official place names or nearby major landmarks over brand names.")

def build_search_response_schema(target_count: int) -> dict:
    """Build a dynamic JSON schema with exact minItems/maxItems to enforce recommendation count."""
    return {
        "type": "object",
        "properties": {
            "response_text": {
                "type": "string",
                "description": "A friendly response message summarizing the search results in Japanese."
            },
            "recommendations": {
                "type": "array",
                "description": f"List of exactly {target_count} recommended places. Must contain exactly {target_count} items - no more, no less.",
                "minItems": target_count,
                "maxItems": target_count,
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Name of the recommended place in Japanese."},
                        "reason": {"type": "string", "description": "Detailed reason for recommendation in Japanese."},
                        "address": {"type": "string", "description": "Full Japanese address starting with prefecture name (都道府県)."},
                        "area": {"type": "string", "description": "General district or city area name, e.g. '上野', '渋谷'."},
                        "category": {"type": "string", "description": "Category in Japanese, e.g. '観光スポット', '飲食店', '神社仏閣'."},
                        "search_query": {"type": "string", "description": "Recognizable landmark/station name for OSM Nominatim geocoding."}
                    },
                    "required": ["name", "reason", "address", "area", "category", "search_query"]
                }
            }
        },
        "required": ["response_text", "recommendations"]
    }

# ---------------------------------------------------------------------------
# MCP Server Implementation
# ---------------------------------------------------------------------------

server = Server("map-search-server")

@server.list_resources()
async def handle_list_resources() -> list[mcp_types.Resource]:
    return [
        mcp_types.Resource(
            uri="ui://map-search/map_index.html",
            name="Map Search UI",
            description="Cesium 3D map for searching and displaying places (restaurants, tourist spots, libraries, parks, etc.)",
            mimeType="text/html;profile=mcp-app"
        )
    ]

@server.read_resource()
async def handle_read_resource(uri: mcp_types.AnyUrl) -> list[mcp_types.TextResourceContents]:
    uri_str = str(uri)
    if uri_str == "ui://map-search/map_index.html":
        html_path = os.path.join(os.path.dirname(__file__), "map_index.html")
        if not os.path.exists(html_path):
            raise FileNotFoundError(f"map_index.html not found at: {html_path}")
        
        with open(html_path, "r", encoding="utf-8") as f:
            html_content = f.read()
        
        csp_meta = {
            "ui": {
                "csp": {
                    "connectDomains": [
                        "https://*.openstreetmap.org",
                        "https://cesium.com",
                        "https://*.cesium.com",
                        "https://cdn.jsdelivr.net",
                        "https://*.jsdelivr.net"
                    ],
                    "resourceDomains": [
                        "https://*.openstreetmap.org",
                        "https://cesium.com",
                        "https://*.cesium.com",
                        "https://cdn.jsdelivr.net",
                        "https://*.jsdelivr.net",
                        "https://fonts.googleapis.com",
                        "https://fonts.gstatic.com"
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
    return [
        mcp_types.Tool(
            name="search_places",
            description=(
                "指定されたクエリに基づいて、飲食店・観光スポット・図書館・公園・博物館・神社仏閣など、"
                "あらゆる種類のスポットを検索して推薦し、ジオコーディングを行ってCesium 3Dマップ上にプロットします。"
                "例: '上野の美術館を3つ教えて', '京都で有名な神社仏閣', '渋谷の図書館', '新宿で人気のラーメン屋'"
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "検索クエリ。場所の種類と地域を含めてください。例: '上野の観光スポットを3つ教えて', '渋谷の図書館', '京都の人気カフェ'"
                    }
                },
                "required": ["query"]
            },
            meta={
                "ui": {
                    "resourceUri": "ui://map-search/map_index.html"
                }
            }
        )
    ]

def extract_requested_count(query: str) -> int | None:
    num_map = {'一': 1, '二': 2, '三': 3, '四': 4, '五': 5, '六': 6, '七': 7, '八': 8, '九': 9, '十': 10}
    # 1. 算用数字 (例: 5つ, 5箇所, 5軒, 5件, 5選, 5個)
    match = re.search(r'(\d+)\s*(?:つ|箇所|個|軒|件|選|名所|店舗|つほど|箇所ほど)', query)
    if match:
        return int(match.group(1))
    
    # 2. 漢数字 (例: 五つ, 三箇所, 三選)
    match = re.search(r'([一二三四五六七八九十]+)\s*(?:つ|箇所|個|軒|件|選|名所|店舗|つほど|箇所ほど)', query)
    if match:
        kanji_num = match.group(1)
        val = num_map.get(kanji_num)
        if val:
            return val
            
    # 3. 単に数字だけ含まれている場合 (例: 「東京 観光スポット 5」)
    match = re.search(r'\b(\d+)\b', query)
    if match:
        return int(match.group(1))
        
    return None

async def generate_search_results(query: str) -> dict:
    query = query.strip()
    if not query:
        raise ValueError("Query is required")
    
    print(f"Processing search request: '{query}'", file=sys.stderr)
    
    # 件数の抽出とプロンプト構築
    requested_count = extract_requested_count(query)
    target_count = requested_count if requested_count is not None else 3
    
    prompt = (
        f"ユーザーのクエリ: {query}\n\n"
        f"【重要指示】\n"
        f"推薦リスト (recommendations) に含めるスポットの数は、正確に {target_count} 個にしてください。\n"
        f"これより少なくしたり多くしたりせず、必ず {target_count} 個のスポットを抽出して応答してください。"
    )
    
    # 1. Initialize Gemini Client
    client = genai.Client(api_key=GEMINI_API_KEY)
    
    # 2. Get structured results from Gemini using dynamic schema
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt,
        config=genai_types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=build_search_response_schema(target_count),
            system_instruction=(
                "あなたは優秀な地域情報ガイドです。"
                "ユーザーのクエリに応じて、飲食店・観光スポット・図書館・公園・博物館・神社仏閣など、"
                "あらゆる種類のスポットを推薦してください。"
                f"推薦する件数は必ず正確に {target_count} 箇所としてください。それ以上でもそれ以下でもいけません。"
                "各スポットについて、正確な住所（address）と、"
                "OpenStreetMap（Nominatim）でヒットしやすい検索クエリ（search_query）を生成してください。"
                "住所には必ず日本の都道府県名から始まる完全な住所（例: 東京都台東区上野4-4-4）を含め、"
                "数字やハイフンは必ず半角（例: 4-4-4）で記述してください。"
                "search_queryにはスポット自体の公式名称や近隣のランドマーク・駅名など"
                "Nominatimが解決しやすい地名を設定してください。"
            )
        ),
    )
    
    # 3. Parse Gemini output
    res_data = json.loads(response.text)
    recommendations = res_data.get("recommendations", [])
    friendly_text = res_data.get("response_text", "")
    
    final_recs = []
    
    # 4. Geocode each place
    for rec in recommendations:
        r_name = rec.get("name")
        reason = rec.get("reason")
        address = rec.get("address", "")
        area = rec.get("area", "")
        category = rec.get("category", "")
        search_q = rec.get("search_query", "")
        
        lat, lon = 35.6812, 139.7671  # Default to Tokyo Station
        coords = None
        
        # Tier 1: Try the specific landmark name directly (most precise for famous spots)
        if search_q:
            full_q = f"{search_q} 日本"
            print(f"Geocoding '{r_name}' - Tier 1 (landmark/official name): '{full_q}'", file=sys.stderr)
            coords = await geocode_with_nominatim(full_q)
        
        # Tier 2: Try the place name + area
        if not coords and r_name and area:
            full_q = f"{r_name} {area} 日本"
            print(f"Geocoding '{r_name}' - Tier 2 (name+area): '{full_q}'", file=sys.stderr)
            coords = await geocode_with_nominatim(full_q)
        
        # Tier 3: Try cleaning address and geocoding
        if not coords and address:
            clean_addr = clean_japan_address(address)
            print(f"Geocoding '{r_name}' - Tier 3 (clean address): '{clean_addr}'", file=sys.stderr)
            coords = await geocode_with_nominatim(clean_addr)
            
        # Tier 4: Fallback to the broad area center
        if not coords and area:
            full_q = f"{area} 日本"
            print(f"Geocoding '{r_name}' - Tier 4 (area fallback): '{full_q}'", file=sys.stderr)
            coords = await geocode_with_nominatim(full_q)
        
        if coords:
            lat, lon = coords
            print(f"  Success: {lat}, {lon}", file=sys.stderr)
        else:
            print(f"  All geocoding tiers failed for {r_name}.", file=sys.stderr)
        
        final_recs.append({
            "name": r_name,
            "reason": reason,
            "address": address,
            "area": area,
            "category": category,
            "lat": lat,
            "lon": lon
        })
        
    result_payload = {
        "response_text": friendly_text,
        "recommendations": final_recs
    }
    
    # Save to local file for standalone browser mode
    try:
        target_dir = os.path.dirname(os.path.abspath(__file__))
        filepath = os.path.join(target_dir, "current_recommendations.json")
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(result_payload, f, ensure_ascii=False, indent=2)
        print(f"Saved search results to {filepath}", file=sys.stderr)
    except Exception as e:
        print(f"Error saving results to file: {e}", file=sys.stderr)
        
    return result_payload

def get_category_emoji(category: str) -> str:
    """Return an emoji icon for a given category."""
    c = category.lower() if category else ""
    if "観光" in c or "名所" in c: return "🏛"
    if "神社" in c or "寺" in c or "仏閣" in c: return "⛩"
    if "公園" in c or "庭園" in c or "自然" in c: return "🌳"
    if "図書館" in c: return "📚"
    if "博物館" in c or "美術館" in c or "ミュージアム" in c: return "🎨"
    if "飲食" in c or "レストラン" in c or "カフェ" in c or "ラーメン" in c: return "🍽"
    if "ジム" in c or "フィットネス" in c or "スポーツ" in c: return "🏋️"
    if "ホテル" in c or "宿" in c: return "🏨"
    if "ショッピング" in c or "商業" in c: return "🛍"
    return "📍"

@server.call_tool()
async def handle_call_tool(name: str, arguments: dict) -> list[mcp_types.TextContent]:
    if name == "search_places":
        query = arguments.get("query", "").strip()
        result_payload = await generate_search_results(query)
        
        # Build a human-readable markdown summary for Claude Desktop display
        recs = result_payload.get("recommendations", [])
        friendly = result_payload.get("response_text", "")
        
        lines = []
        if friendly:
            lines.append(friendly)
            lines.append("")
        
        for i, rec in enumerate(recs, 1):
            emoji = get_category_emoji(rec.get("category", ""))
            name_str = rec.get("name", "不明")
            category_str = rec.get("category", "")
            reason_str = rec.get("reason", "")
            address_str = rec.get("address", "")
            lat = rec.get("lat", 0)
            lon = rec.get("lon", 0)
            maps_url = f"https://www.google.com/maps/search/?api=1&query={lat},{lon}"
            
            lines.append(f"### {i}. {emoji} {name_str}")
            if category_str:
                lines.append(f"**カテゴリ:** {category_str}")
            lines.append(f"{reason_str}")
            lines.append(f"📍 {address_str}")
            lines.append(f"🗺 [Google Mapsで表示]({maps_url})")
            lines.append(f"🌐 座標: {lat:.5f}, {lon:.5f}")
            lines.append("")
        
        markdown_text = "\n".join(lines)
        
        return [
            mcp_types.TextContent(
                type="text",
                text=markdown_text
            ),
            mcp_types.TextContent(
                type="text",
                text=json.dumps(result_payload, ensure_ascii=False)
            )
        ]
    raise ValueError(f"Tool not found: {name}")

class CustomHTTPRequestHandler(SimpleHTTPRequestHandler):
    def do_GET(self):
        parsed_url = urllib.parse.urlparse(self.path)
        if parsed_url.path == '/api/search':
            query_params = urllib.parse.parse_qs(parsed_url.query)
            query = query_params.get('query', [''])[0].strip()
            if not query:
                self.send_response(400)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(json.dumps({"error": "Query is required"}).encode('utf-8'))
                return
            
            try:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                result_payload = loop.run_until_complete(generate_search_results(query))
                loop.close()
                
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
    server_address = ('', 8000)
    target_dir = os.path.dirname(os.path.abspath(__file__))
    handler = lambda *args, **kwargs: CustomHTTPRequestHandler(*args, directory=target_dir, **kwargs)
    try:
        httpd = HTTPServer(server_address, handler)
        print("HTTP Server running on port 8000...", file=sys.stderr)
        httpd.serve_forever()
    except Exception as e:
        print(f"Failed to start HTTP Server: {e}", file=sys.stderr)

async def main():
    # Start HTTP server on port 8000 in a background thread
    threading.Thread(target=run_http_server, daemon=True).start()
    
    print("Starting Map Search MCP Server...", file=sys.stderr)
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options()
        )

if __name__ == "__main__":
    asyncio.run(main())
