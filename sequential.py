import time
from core import process_files

def split_tasks(files, task_size):
    return [files[i:i + task_size] for i in range(0, len(files), task_size)]

def run_sequential(files, model, task_size):
    ids, failed = [], []
    chunk_s = embed_s = 0.0
    tasks = split_tasks(files, task_size)

    t0 = time.perf_counter()
    for task in tasks:
        r = process_files(model, task)
        ids.extend(r["ids"])
        failed.extend(r["failed"])
        chunk_s += r["chunk_s"]
        embed_s += r["embed_s"]
    compute_s = time.perf_counter() - t0  

    busy = chunk_s + embed_s
    return {
        "ids": ids,
        "failed": failed,
        "n_files": len(files),
        "n_tasks": len(tasks),
        "chunk_s": chunk_s,
        "embed_s": embed_s,
        "compute_s": compute_s,
        "busy_max_s": busy,
        "busy_mean_s": busy,
    }