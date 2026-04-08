#!/usr/bin/env python3
"""Gold ICT Bot — Beautiful Live Trading Dashboard v2.
Serves at http://localhost:8888  |  Auto-refreshes every 3 seconds.
"""
from __future__ import annotations
import json
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

PORT = 8888
STATE_FILE = Path(__file__).resolve().with_name("gold_state.json")

HTML = open(Path(__file__).resolve().with_name("gold_dashboard.html")).read() if Path(__file__).resolve().with_name("gold_dashboard.html").exists() else "<h1>Loading...</h1>"

class DashboardHandler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            # Read HTML fresh each request so edits are live
            html_file = Path(__file__).resolve().with_name("gold_dashboard.html")
            if html_file.exists():
                self.wfile.write(html_file.read_bytes())
            else:
                self.wfile.write(b"<h1>gold_dashboard.html not found</h1>")
        elif self.path.startswith("/state"):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            try:
                data = STATE_FILE.read_text()
            except FileNotFoundError:
                data = '{"error":"Bot not started yet","timestamp":null}'
            self.wfile.write(data.encode())
        else:
            self.send_error(404)
    def log_message(self, *_):
        pass

def main():
    server = HTTPServer(("0.0.0.0", PORT), DashboardHandler)
    print(f"\n  ⚜  Gold ICT Dashboard  →  http://localhost:{PORT}\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()

if __name__ == "__main__":
    main()
