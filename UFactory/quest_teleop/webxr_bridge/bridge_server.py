#!/usr/bin/env python3
import asyncio
import functools
import http.server
import json
import os
import ssl
import threading
import time

import websockets

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
CERT_FILE = os.path.join(BASE_DIR, "certs", "cert.pem")
KEY_FILE = os.path.join(BASE_DIR, "certs", "key.pem")

HTTPS_PORT = 8443
WSS_PORT = 8444
PRINT_INTERVAL = 0.3  # seconds, throttle terminal output so it stays readable

_last_print = 0.0


def run_https_server():
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=STATIC_DIR)
    httpd = http.server.HTTPServer(("0.0.0.0", HTTPS_PORT), handler)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(certfile=CERT_FILE, keyfile=KEY_FILE)
    httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)
    print(f"[https] serving {STATIC_DIR} on https://0.0.0.0:{HTTPS_PORT}")
    httpd.serve_forever()


async def handle_ws(websocket):
    global _last_print
    print(f"[wss] client connected: {websocket.remote_address}")
    try:
        async for message in websocket:
            data = json.loads(message)
            now = time.monotonic()
            if now - _last_print < PRINT_INTERVAL:
                continue
            _last_print = now
            for c in data.get("controllers", []):
                pos = [round(v, 4) for v in c["position"]]
                ori = [round(v, 4) for v in c["orientation"]]
                btns = c.get("buttons", [])
                trig = btns[0]["value"] if len(btns) > 0 else 0.0
                grip = btns[1]["value"] if len(btns) > 1 else 0.0
                print(f"  {c['handedness']:5s} pos={pos} ori={ori} trig={trig:.2f} grip={grip:.2f}")
    except websockets.exceptions.ConnectionClosed:
        pass
    finally:
        print("[wss] client disconnected")


async def run_wss_server():
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(certfile=CERT_FILE, keyfile=KEY_FILE)
    async with websockets.serve(handle_ws, "0.0.0.0", WSS_PORT, ssl=ctx):
        print(f"[wss] listening on wss://0.0.0.0:{WSS_PORT}")
        await asyncio.Future()  # run forever


def main():
    threading.Thread(target=run_https_server, daemon=True).start()
    asyncio.run(run_wss_server())


if __name__ == "__main__":
    main()
