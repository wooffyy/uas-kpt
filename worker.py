import argparse
import os
import time
from core import embed, resolve_factory, set_threads
from protocol import connect, recv_msg, send_msg, vecs_to_blob

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--threads", type=int, default=1, help="thread per worker; 0 = default PyTorch")
    ap.add_argument("--model-factory", default="core:load_model")
    ap.add_argument("--worker-id", default=None)
    a = ap.parse_args()

    wid = a.worker_id or f"w{os.getpid()}"
    sock = connect(a.host, a.port, timeout=None, retries=240, delay=0.5)
    send_msg(sock, {"type": "hello", "worker_id": wid, "pid": os.getpid(), "threads": a.threads})

    set_threads(a.threads or None)
    model = resolve_factory(a.model_factory)()
    embed(model, ["passage: pemanasan"])
    send_msg(sock, {"type": "ready"})
    print(f"[{wid}] siap", flush=True)

    done = 0
    while True:
        send_msg(sock, {"type": "request"}) 
        h, _ = recv_msg(sock)
        if h["type"] == "shutdown":
            break
        if h["type"] == "none":
            continue
        t0 = time.perf_counter()
        vecs = embed(model, h["texts"])
        busy = time.perf_counter() - t0
        send_msg(sock, {"type": "result", "task_id": h["task_id"], "n": int(vecs.shape[0]),
                        "dim": int(vecs.shape[1]), "busy_s": busy}, vecs_to_blob(vecs))
        done += 1
    print(f"[{wid}] berhenti setelah {done} tugas", flush=True)

if __name__ == "__main__":
    main()
