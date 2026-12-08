import argparse
import random
import socket
import threading
import time
import numpy as np
from collections import defaultdict, deque
from pathlib import Path
from core import chunk_sop, embed, list_docs, parse_header, revise_copy
from protocol import blob_to_vecs, recv_msg, send_msg

def prepare(paths):
    recs = []
    for p in paths:
        meta, body = parse_header(Path(p).read_text(encoding="utf-8"))
        for r in chunk_sop(meta, body):
            r["path"] = str(p)
            recs.append(r)
    return recs

def plan_update(recs, existing):
    new_ids = {r["id"] for r in recs}
    kodes = {r["payload"]["kode"] for r in recs}
    to_embed = [r for r in recs if existing.get(r["id"], ("", ""))[0] != r["payload"]["content_hash"]]
    stale = [i for i, (_, kode) in existing.items() if kode in kodes and i not in new_ids]
    return to_embed, stale

def local_embedder(model):
    def run(groups):
        out = []
        for g in groups:
            t0 = time.perf_counter()
            out.append((embed(model, g), time.perf_counter() - t0))
        return out
    return run

class Master:
    def __init__(self, host="127.0.0.1", port=5555, task_timeout=120.0):
        self.host, self.port, self.task_timeout = host, port, task_timeout
        self.cv = threading.Condition()
        self.pending = deque()
        self.inflight = {}    # task_id -> (task, worker_id, batas_waktu)
        self.results = {}     # task_id -> (vecs, busy_s)
        self.finished = set()
        self.conns = {}       # worker_id -> {"ready": bool}
        self.shutdown = False
        self.requeued = 0
        self._next_id = 0
        self._stop = False
        self._srv = None
    
    def start(self):
        s = socket.socket()
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((self.host, self.port))
        s.listen(64)
        self._srv = s
        threading.Thread(target=self._accept_loop, daemon=True).start()
        threading.Thread(target=self._watchdog, daemon=True).start()

    def close(self):
        self._stop = True
        if self._srv:
            self._srv.close()

    def _accept_loop(self):
        while not self._stop:
            try:
                conn, _ = self._srv.accept()
            except OSError:
                return
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn):
        wid = None
        try:
            while True:
                h, blob = recv_msg(conn)
                t = h["type"]
                if t == "hello":
                    wid = h["worker_id"]
                    with self.cv:
                        self.conns[wid] = {"ready": False}
                elif t == "ready":
                    with self.cv:
                        self.conns[wid]["ready"] = True
                        self.cv.notify_all()
                elif t == "request":
                    task = self._next_task(wid)
                    if task == "shutdown":
                        send_msg(conn, {"type": "shutdown"})
                        break
                    if task is None:
                        send_msg(conn, {"type": "none"})
                    else:
                        send_msg(conn, {"type": "task", "task_id": task["task_id"], "texts": task["texts"]})
                elif t == "result":
                    self._on_result(h, blob)
        except (ConnectionError, OSError, ValueError, KeyError):
            pass
        finally:
            self._worker_lost(wid)
            conn.close()

    def _next_task(self, wid):
        with self.cv:
            end = time.monotonic() + 1.0
            while True:
                if self.shutdown:
                    return "shutdown"
                while self.pending:
                    task = self.pending.popleft()
                    if task["task_id"] in self.results or task["task_id"] in self.finished:
                        continue  # sudah diselesaikan worker lain
                    self.inflight[task["task_id"]] = (task, wid, time.monotonic() + self.task_timeout)
                    return task
                left = end - time.monotonic()
                if left <= 0:
                    return None
                self.cv.wait(left)

    def _on_result(self, h, blob):
        tid = h["task_id"]
        vecs = blob_to_vecs(blob, h["n"], h["dim"]).copy()
        with self.cv:
            if tid in self.results or tid in self.finished:
                return
            self.results[tid] = (vecs, h["busy_s"])
            self.inflight.pop(tid, None)
            self.cv.notify_all()

    def _worker_lost(self, wid):
        if wid is None:
            return
        with self.cv:
            self.conns.pop(wid, None)
            for tid, (task, w, _) in list(self.inflight.items()):
                if w == wid:
                    del self.inflight[tid]
                    self.pending.appendleft(task)
                    self.requeued += 1
            self.cv.notify_all()

    def _watchdog(self):
        while not self._stop:
            time.sleep(1.0)
            now = time.monotonic()
            with self.cv:
                for tid, (task, _, deadline) in list(self.inflight.items()):
                    if now > deadline:
                        del self.inflight[tid]
                        self.pending.appendleft(task)
                        self.requeued += 1
                        self.cv.notify_all()

    def n_ready(self):
        with self.cv:
            return sum(1 for c in self.conns.values() if c["ready"])

    def wait_workers(self, n, timeout=600.0):
        end = time.monotonic() + timeout
        with self.cv:
            while sum(1 for c in self.conns.values() if c["ready"]) < n:
                left = end - time.monotonic()
                if left <= 0:
                    raise TimeoutError(f"worker siap kurang dari {n}")
                self.cv.wait(min(left, 1.0))

    def shutdown_workers(self, wait=20.0):
        with self.cv:
            self.shutdown = True
            self.cv.notify_all()
            end = time.monotonic() + wait
            while self.conns and time.monotonic() < end:
                self.cv.wait(0.2)
            self.shutdown = False

    def run_tasks(self, groups, timeout=900.0):
        if groups and self.n_ready() == 0:
            raise RuntimeError("tidak ada worker siap")
        with self.cv:
            tasks = []
            for g in groups:
                self._next_id += 1
                tasks.append({"task_id": self._next_id, "texts": g})
            tids = [t["task_id"] for t in tasks]
            self.pending.extend(tasks)
            self.cv.notify_all()
            end = time.monotonic() + timeout
            while not all(t in self.results for t in tids):
                left = end - time.monotonic()
                if left <= 0:
                    raise TimeoutError("tugas tidak selesai tepat waktu")
                self.cv.wait(min(left, 1.0))
            out = [self.results.pop(t) for t in tids]
            self.finished.update(tids)
        return out

    def update(self, paths, primary, replica=None, embedder=None, task_size=1):
        t0 = time.perf_counter()
        recs = prepare(paths)
        to_embed, stale = plan_update(recs, primary.hashes())

        by_file = defaultdict(list)
        for r in to_embed:
            by_file[r["path"]].append(r)
        files = list(by_file)
        groups = [[r for f in files[i:i + task_size] for r in by_file[f]]
                  for i in range(0, len(files), task_size)]
        texts = [[r["embed_text"] for r in g] for g in groups]
        t1 = time.perf_counter()

        req0 = self.requeued
        results = embedder(texts) if embedder else self.run_tasks(texts)
        t2 = time.perf_counter()

        ids, payloads, vecs = [], [], []
        for g, (v, _) in zip(groups, results):
            ids += [r["id"] for r in g]
            payloads += [r["payload"] for r in g]
            vecs.append(v)
        vecs = np.vstack(vecs) if vecs else np.empty((0, 0), dtype=np.float32)
        primary.upsert(ids, vecs, payloads)
        primary.delete(stale)
        t3 = time.perf_counter()

        if replica is not None:
            replica.upsert(ids, vecs, payloads)
            replica.delete(stale)
        t4 = time.perf_counter()

        return {
            "n_chunks": len(recs), "n_embedded": len(to_embed), "n_skipped": len(recs) - len(to_embed),
            "n_deleted": len(stale), "n_tasks": len(groups),
            "t_prep_s": t1 - t0, "t_embed_s": t2 - t1, "t_primary_s": t3 - t2, "t_replica_s": t4 - t3,
            "requeued": self.requeued - req0,
            "sample_id": ids[0] if ids else None, "sample_vec": vecs[0] if len(ids) else None,
        }

def main():
    from replica import ReplicaClient
    from store import QdrantStore

    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default="docs")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--workers", type=int, default=2, help="tunggu sampai sebanyak ini worker siap")
    ap.add_argument("--replica-port", type=int, default=0, help="0 = tanpa replika")
    ap.add_argument("--store", default="results/store_demo/primary")
    ap.add_argument("--rev-k", type=int, default=0, help="setelah indeks awal, revisi k dokumen acak")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    files = list_docs(a.docs)
    m = Master(a.host, a.port)
    m.start()
    print(f"master mendengarkan di {a.host}:{a.port}; menunggu {a.workers} worker siap...", flush=True)
    m.wait_workers(a.workers)
    primary = QdrantStore(a.store)
    replica = ReplicaClient(a.host, a.replica_port) if a.replica_port else None

    def show(label, r):
        print(f"[{label}] chunk={r['n_chunks']} embed={r['n_embedded']} lewati={r['n_skipped']} hapus={r['n_deleted']} "
              f"tugas={r['n_tasks']} | prep={r['t_prep_s']:.2f}s embed={r['t_embed_s']:.2f}s "
              f"primer={r['t_primary_s']:.2f}s replika={r['t_replica_s']:.2f}s | diulang={r['requeued']}")

    show("indeks awal", m.update(files, primary, replica))
    if a.rev_k:
        work = Path(a.store).parent / "rev_docs"
        work.mkdir(parents=True, exist_ok=True)
        paths = []
        for p in random.Random(a.seed).sample(files, min(a.rev_k, len(files))):
            revise_copy(p, work / p.name, rev=1)
            paths.append(work / p.name)
        show(f"revisi {len(paths)} dokumen", m.update(paths, primary, replica))
        show("ulang tanpa perubahan", m.update(paths, primary, replica))
    m.shutdown_workers()
    m.close()

if __name__ == "__main__":
    main()
