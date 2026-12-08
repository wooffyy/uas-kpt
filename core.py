import hashlib
import importlib
import os
import re
import uuid
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

MODEL_NAME = os.environ.get("KPT_MODEL", "intfloat/multilingual-e5-small")

_HEADER_RE = re.compile(r"^\ufeff?\s*---\s*\r?\n(.*?)\r?\n---\s*\r?\n(.*)$", re.DOTALL)
_H2_RE = re.compile(r"^##\s+(.+)$", re.MULTILINE)
_H3_RE = re.compile(r"^###\s+(.+)$", re.MULTILINE)

def set_threads(n):
    if n is not None:
        n = int(n)
        os.environ["OMP_NUM_THREADS"] = str(n)
        os.environ["MKL_NUM_THREADS"] = str(n)
        os.environ["OPENBLAS_NUM_THREADS"] = str(n)
        torch.set_num_threads(n)
    return torch.get_num_threads()

def load_model(model_name=MODEL_NAME):
    return SentenceTransformer(model_name, device="cpu")

def resolve_factory(spec):
    mod_name, fn_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    return getattr(mod, fn_name)

def embed(model, texts, batch_size=32):
    if not texts:
        dim = model.get_sentence_embedding_dimension()
        return np.empty((0, dim), dtype=np.float32)
    vecs = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return np.asarray(vecs, dtype=np.float32)

def list_docs(docs_dir):
    return sorted(Path(docs_dir).glob("*.md"))

def parse_header(text):
    m = _HEADER_RE.match(text)
    if not m:
        raise ValueError("format header not found")
    lines = [ln.strip() for ln in m.group(1).splitlines() if ln.strip()]
    if len(lines) < 4:
        raise ValueError("format header not found")
    versi = re.sub(r"^versi\s*:?\s*", "", lines[3], flags=re.IGNORECASE).strip()
    meta = {
        "kode": lines[0],
        "judul": lines[1],
        "perusahaan": lines[2],
        "versi": versi,
    }
    return meta, m.group(2).strip()

def _split_sections(body):
    h2_matches = list(_H2_RE.finditer(body))
    if not h2_matches:
        return [("Isi Dokumen", body.strip())]

    sections = []
    for i, m in enumerate(h2_matches):
        title = m.group(1).strip()
        start = m.end()
        end = h2_matches[i + 1].start() if i + 1 < len(h2_matches) else len(body)
        sec_body = body[start:end].strip()

        if title.startswith("5.") and _H3_RE.search(sec_body):
            h3_matches = list(_H3_RE.finditer(sec_body))
            for j, sm in enumerate(h3_matches):
                sub_title = sm.group(1).strip()
                s_start = sm.end()
                s_end = h3_matches[j + 1].start() if j + 1 < len(h3_matches) else len(sec_body)
                sub_body = sec_body[s_start:s_end].strip()
                if sub_body:
                    sections.append((sub_title, sub_body))
        else:
            if sec_body:
                sections.append((title, sec_body))
    return sections

def chunk_sop(meta, body):
    chunks = []
    for bagian, isi in _split_sections(body):
        cid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{meta['kode']}::{bagian}"))
        clean_text = f"{meta['kode']} - {meta['judul']} | {bagian}\n{isi}"
        content_hash = hashlib.sha256(clean_text.encode("utf-8")).hexdigest()
        chunks.append({
            "id": cid,
            "embed_text": f"passage: {clean_text}",
            "text": clean_text,
            "payload": {
                "kode": meta["kode"],
                "judul": meta["judul"],
                "perusahaan": meta["perusahaan"],
                "versi": meta["versi"],
                "bagian": bagian,
                "content_hash": content_hash,
                "text": clean_text,
            },
        })
    return chunks

def ids_hash(ids):
    joined = "\n".join(sorted(set(ids))).encode("utf-8")
    return hashlib.sha256(joined).hexdigest()[:16]

def hashes_digest(hashes_map):
    items = [f"{cid}:{ch}:{kd}" for cid, (ch, kd) in sorted(hashes_map.items())]
    return hashlib.sha256("\n".join(items).encode("utf-8")).hexdigest()[:16]

def revise_copy(src_path, dst_path, rev=1):
    meta, body = parse_header(Path(src_path).read_text(encoding="utf-8"))
    lines = body.splitlines()
    out_lines = []
    for ln in lines:
        out_lines.append(ln)
        if ln.startswith("## ") and not ln.startswith("## 5."):
            out_lines.append(f"[Revisi {rev}: pembaruan parameter operasional berkala.]")
        elif ln.startswith("### "):
            out_lines.append(f"[Revisi {rev}: pembaruan langkah kerja lini produksi.]")
    new_doc = (
        f"---\n"
        f"{meta['kode']}\n"
        f"{meta['judul']}\n"
        f"{meta['perusahaan']}\n"
        f"versi 1.{rev}\n"
        f"---\n\n"
        + "\n".join(out_lines)
        + "\n"
    )
    Path(dst_path).write_text(new_doc, encoding="utf-8")

def process_files(paths, model):
    recs = []
    for p in paths:
        meta, body = parse_header(Path(p).read_text(encoding="utf-8"))
        recs.extend(chunk_sop(meta, body))
    vecs = embed(model, [r["embed_text"] for r in recs])
    for r, v in zip(recs, vecs):
        r["vector"] = v
    return recs