"""Run a capture server on a trusted LAN with python -m tools.capture_app.server.

POST JSON fields: symbol_id or char plus strokes (CSS x/y, pressure, elapsed ms).
Delete with symbol_id and variant_id or zero-based variant_index. For photos,
image_base64 accepts either bare base64 or a data URL. Requests use UTF-8.
"""

import argparse
import ipaddress
import json
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from src.config import DATA_DIR
from .samples import InvalidSample, SampleStore


STATIC_DIR = Path(__file__).resolve().parent
STATIC = {"/": ("index.html", "text/html; charset=utf-8"),
          "/mark.svg": ("mark.svg", "image/svg+xml"),
          "/app.js": ("app.js", "text/javascript; charset=utf-8"),
          "/ink.js": ("ink.js", "text/javascript; charset=utf-8"),
          "/style.css": ("style.css", "text/css; charset=utf-8")}
PHOTO_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".webp": "image/webp"}


def lan_ipv4() -> str:
    """Prefer a home LAN over VPN routes and virtual switch gateways."""
    addresses = []
    try:
        # UDP connect selects a local interface without transmitting data.
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("192.0.2.1", 80))
            addresses.append(sock.getsockname()[0])
    except OSError:
        pass
    try:
        addresses.extend(socket.gethostbyname_ex(socket.gethostname())[2])
    except OSError:
        pass
    private = [addr for addr in addresses if ipaddress.ip_address(addr).is_private
               and not addr.startswith(("127.", "169.254.", "0."))]
    return min(private, key=lambda ip: (ip.endswith(".1"), not ip.startswith("192.168.")),
               default="127.0.0.1")


class CaptureServer(ThreadingHTTPServer):
    def __init__(self, address, data_dir):
        self.store = SampleStore(Path(data_dir))
        super().__init__(address, Handler)


class Handler(BaseHTTPRequestHandler):
    server: CaptureServer
    timeout = 30

    def send_bytes(self, status, content_type, data):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, data, status=200):
        self.send_bytes(status, "application/json; charset=utf-8",
                        json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))

    def do_GET(self):
        self.dispatch("GET")

    def do_POST(self):
        self.dispatch("POST")

    def dispatch(self, method):
        try:
            path = urlsplit(self.path).path
            if method == "GET":
                self.get_resource(path)
            else:
                self.post_resource(path)
        except InvalidSample as error:
            self.send_json({"error": str(error)}, 400)
        except (ConnectionError, TimeoutError):
            self.close_connection = True
        except (OSError, ValueError) as error:
            self.log_error("%s", error)
            self.send_json({"error": "读写失败，请检查电脑端日志"}, 500)

    def get_resource(self, path):
        store = self.server.store
        if path in STATIC:
            filename, mime = STATIC[path]
            return self.send_bytes(200, mime, (STATIC_DIR / filename).read_bytes())
        if path == "/api/inventory":
            return self.send_json(store.get_inventory())
        if path == "/api/samples":
            return self.send_json(store.get_samples())
        if path == "/api/paper_photos":
            return self.send_json({"photos": store.get_photos()})
        if path.startswith("/paper_photos/"):
            photo = store.photo_path(path.removeprefix("/paper_photos/"))
            if photo:
                return self.send_bytes(200, PHOTO_TYPES[photo.suffix], photo.read_bytes())
        self.send_json({"error": "未找到该资源"}, 404)

    def post_resource(self, path):
        store = self.server.store
        handlers = {
            "/api/save_symbol": store.save_symbol,
            "/api/delete_symbol_variant": store.delete_symbol_variant,
            "/api/save_sdt_ref": lambda body: store.save_hanzi(body, reference=True),
            "/api/save_hanzi_override": lambda body: store.save_hanzi(body, reference=False),
            "/api/upload_paper_photo": store.upload_photo,
        }
        if path not in handlers:
            return self.send_json({"error": "未找到该接口"}, 404)
        if self.headers.get("Sec-Fetch-Site") == "cross-site":
            return self.send_json({"error": "请在采集页面操作"}, 403)
        if self.headers.get_content_type() != "application/json":
            return self.send_json({"error": "需要 application/json"}, 415)
        limit = (32 if path == "/api/upload_paper_photo" else 4) * 1024 * 1024
        try:
            length = int(self.headers.get("Content-Length", ""))
            if length <= 0:
                raise ValueError
            if length > limit:
                return self.send_json({"error": "数据过大，请减小文件或笔画数量"}, 413)
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(body, dict):
                raise ValueError
        except (ValueError, RecursionError):
            raise InvalidSample("需要有效的 JSON 对象") from None
        result = handlers[path](body)
        self.send_json({"ok": True, **result})


def create_server(host="127.0.0.1", port=8765, data_dir=DATA_DIR) -> CaptureServer:
    return CaptureServer((host, port), data_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    with create_server(args.host, args.port, args.data_dir) as server:
        host, port = server.server_address
        if host == "0.0.0.0":
            host = lan_ipv4()
        label = "Local only" if host.startswith("127.") else "Tablet (LAN)"
        print(f"{label}: http://{host}:{port}/", flush=True)
        print("Use a trusted network. Ctrl+C to stop.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
