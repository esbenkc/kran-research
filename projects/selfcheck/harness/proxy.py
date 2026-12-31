"""CONNECT proxy that lets the sandboxed checker reach the model API and nothing else.

usage: proxy.py PORT LOGFILE
Every request is logged as ALLOW or DENY with its host.
"""
import re
import select
import socket
import sys
import threading
import time

ALLOWED = re.compile(r"^([a-z0-9-]+\.)*(openai\.com|chatgpt\.com)$")
PORT, LOG = int(sys.argv[1]), open(sys.argv[2], "a", buffering=1)


def pump(a, b):
    try:
        while True:
            ready, _, _ = select.select([a, b], [], [], 900)
            if not ready:
                return
            for s in ready:
                data = s.recv(65536)
                if not data:
                    return
                (b if s is a else a).sendall(data)
    except OSError:
        pass  # either side hung up
    finally:
        a.close()
        b.close()


def handle(client):
    head = b""
    while b"\r\n\r\n" not in head and len(head) < 65536:
        part = client.recv(4096)
        if not part:
            client.close()
            return
        head += part
    method, target = head.split(b"\r\n", 1)[0].decode("latin1").split(" ")[:2]
    host, _, port = target.partition(":")
    ok = method == "CONNECT" and port == "443" and ALLOWED.match(host)
    LOG.write(f"{time.strftime('%F %T')} {'ALLOW' if ok else 'DENY'} {method} {target}\n")
    if not ok:
        client.sendall(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
        client.close()
        return
    try:
        upstream = socket.create_connection((host, 443), timeout=30)
    except OSError as e:
        LOG.write(f"{time.strftime('%F %T')} UPSTREAM {host} {e}\n")
        client.sendall(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n")
        client.close()
        return
    client.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
    pump(client, upstream)


server = socket.socket()
server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
server.bind(("127.0.0.1", PORT))
server.listen(64)
while True:
    conn, _ = server.accept()
    threading.Thread(target=handle, args=(conn,), daemon=True).start()
