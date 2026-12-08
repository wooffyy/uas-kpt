import multiprocessing as mp
import os
import time
from collections import defaultdict
from core import embed, load_model, process_files, set_threads
from sequential import split_tasks

_model = None  # satu copy model per proses worker

def _init_worker(threads, barrier, model_factory):
    global _model
    set_threads(threads)
    _model = model_factory()
    embed(_model, ["passage: pemanasan"])
    barrier.wait(timeout=900)

def _work(paths):
    r = process_files(_model, paths)
    return {
        "pid": os.getpid(),
        "ids": r["ids"],
        "payloads": r["payloads"],
        "vecs": r["vecs"],
        "failed": r["failed"],
        "chunk_s": r["chunk_s"],
        "embed_s": r["embed_s"],
    }

def run_multiproc(files, task_size, workers, threads=1, model_factory=load_model):
    os.environ["OMP_NUM_THREADS"] = str(threads if threads is not None else os.cpu_count())
    os.environ["MKL_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"]

    ctx = mp.get_context("spawn")  
    tasks = split_tasks(files, task_size)

    t0 = time.perf_counter()
    barrier = ctx.Barrier(workers + 1)
    pool = ctx.Pool(workers, initializer=_init_worker, initargs=(threads, barrier, model_factory))
    try:
        barrier.wait(timeout=900)
        startup_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        results = list(pool.imap_unordered(_work, tasks))
        compute_s = time.perf_counter() - t1
    finally:
        pool.terminate()
        pool.join()

    ids, failed = [], []
    chunk_s = embed_s = 0.0
    busy = defaultdict(float)
    for r in results:
        ids.extend(r["ids"])
        failed.extend(r["failed"])
        chunk_s += r["chunk_s"]
        embed_s += r["embed_s"]
        busy[r["pid"]] += r["chunk_s"] + r["embed_s"]

    return {
        "ids": ids,
        "failed": failed,
        "n_files": len(files),
        "n_tasks": len(tasks),
        "startup_s": startup_s,
        "chunk_s": chunk_s,   
        "embed_s": embed_s,   
        "compute_s": compute_s,
        "busy_max_s": max(busy.values()) if busy else 0.0,
        "busy_mean_s": sum(busy.values()) / workers,
    }