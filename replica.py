import argparse
import os
import socket
import threading
from protocol import blob_to_vecs, connect, recv_msg, send_msg, vecs_to_blob
from store import QdrantStore

class ReplicaClient:
    def __init__(self, host="127.0.0.1", port=5556, timeout=120.0, retries=60):
        self.sock = connect(host, port, timeout=timeout, retries=retries)

    def _call(self, header, blob=b""):
        send_msg(self.sock, header, blob)
        h, b = recv_msg(self.sock)
        if h.get("type") != "ack":
            raise RuntimeError(f"replika menolak: {h}")
        return h, b

    def upsert(self, ids, vecs, payloads):
        if len(ids):
            self._call({"type": "upsert", "ids": ids, "payloads": payloads,
                        "n": len(ids), "dim": int(vecs.shape[1])}, vecs_to_blob(vecs))

    def delete(self, ids):
        if ids:
            self._call({"type": "delete", "ids": list(ids)})

    def digest(self):
        h, _ = self._call({"type": "digest"})
        return {k: tuple(v) for k, v in h["hashes"].items()}

    def count(self):
        return self._call({"type": "count"})[0]["count"]

    def search(self, vec, k=3):
        h, _ = self._call({"type": "search", "dim": int(len(vec)), "k": k}, vecs_to_blob(vec.reshape(1, -1)))
        return h["hits"]

    def shutdown(self):
        try:
            self._call({"type": "shutdown"})
        except Exception:
            pass

    def close(self):
        self.sock.close()

def serve(host, port, path):
    store = QdrantStore(path)
    lock = threading.Lock()
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(16)
    print(f"replika siap di {host}:{port}, penyimpanan {path}", flush=True)

    def handle(conn):
        try:
            while True:
                h, blob = recv_msg(conn)
                t = h["type"]
                with lock:
                    if t == "upsert":
                        store.upsert(h["ids"], blob_to_vecs(blob, h["n"], h["dim"]), h["payloads"])
                        reply = {"type": "ack", "count": store.count()}
                    elif t == "delete":
                        store.delete(h["ids"])
                        reply = {"type": "ack", "count": store.count()}
                    elif t == "digest":
                        reply = {"type": "ack", "hashes": store.hashes()}
                    elif t == "count":
                        reply = {"type": "ack", "count": store.count()}
                    elif t == "search":
                        reply = {"type": "ack", "hits": store.search(blob_to_vecs(blob, 1, h["dim"])[0], h["k"])}
                    elif t == "shutdown":
                        send_msg(conn, {"type": "ack"})
                        store.close()
                        os._exit(0)
                    else:
                        reply = {"type": "error", "msg": f"tipe tak dikenal: {t}"}
                send_msg(conn, reply)
        except (ConnectionError, OSError, ValueError):
            pass
        finally:
            conn.close()

    while True:
        conn, _ = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        threading.Thread(target=handle, args=(conn,), daemon=True).start()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5556)
    ap.add_argument("--path", default="results/store_replica")
    a = ap.parse_args()
    serve(a.host, a.port, a.path)
