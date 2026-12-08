import json
import socket
import struct
import time
import numpy as np

_HDR = struct.Struct(">II")

def send_msg(sock, header, blob=b""):
    h = json.dumps(header, ensure_ascii=False).encode("utf-8")
    sock.sendall(_HDR.pack(len(h), len(blob)) + h + blob)

def _recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(1 << 20, n - len(buf)))
        if not chunk:
            raise ConnectionError("koneksi ditutup")
        buf.extend(chunk)
    return bytes(buf)

def recv_msg(sock):
    hl, bl = _HDR.unpack(_recv_exact(sock, _HDR.size))
    header = json.loads(_recv_exact(sock, hl).decode("utf-8"))
    blob = _recv_exact(sock, bl) if bl else b""
    return header, blob

def vecs_to_blob(v):
    return np.ascontiguousarray(v, dtype=np.float32).tobytes()

def blob_to_vecs(blob, n, dim):
    return np.frombuffer(blob, dtype=np.float32).reshape(n, dim)

def connect(host, port, timeout=None, retries=1, delay=0.5):
    last = None
    for _ in range(retries):
        try:
            s = socket.create_connection((host, port), timeout=5)
            s.settimeout(timeout)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            return s
        except OSError as e:
            last = e
            time.sleep(delay)
    raise ConnectionError(f"tidak bisa tersambung ke {host}:{port}: {last}")