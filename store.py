import threading
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointIdsList, PointStruct, VectorParams

COLLECTION = "lsp_sop"

class QdrantStore:
    def __init__(self, path, collection=COLLECTION):
        self.client = QdrantClient(path=str(path))
        self.collection = collection
        self._lock = threading.Lock()

    def _exists(self):
        return self.client.collection_exists(self.collection)

    def hashes(self):
        out = {}
        if not self._exists():
            return out
        offset = None
        while True:
            pts, offset = self.client.scroll(
                self.collection, limit=500, offset=offset,
                with_payload=["content_hash", "kode"], with_vectors=False,
            )
            for p in pts:
                out[str(p.id)] = (p.payload.get("content_hash", ""), p.payload.get("kode", ""))
            if offset is None:
                return out

    def upsert(self, ids, vecs, payloads, batch=256):
        if not len(ids):
            return
        with self._lock:
            if not self._exists():
                self.client.create_collection(
                    self.collection,
                    vectors_config=VectorParams(size=int(vecs.shape[1]), distance=Distance.COSINE),
                )
            for i in range(0, len(ids), batch):
                j = min(i + batch, len(ids))
                pts = [PointStruct(id=ids[x], vector=vecs[x].tolist(), payload=payloads[x]) for x in range(i, j)]
                self.client.upsert(self.collection, points=pts)

    def delete(self, ids):
        if ids and self._exists():
            with self._lock:
                self.client.delete(self.collection, points_selector=PointIdsList(points=list(ids)))

    def count(self):
        return self.client.count(self.collection).count if self._exists() else 0

    def search(self, vec, k=3):
        res = self.client.query_points(self.collection, query=[float(x) for x in vec], limit=k)
        return [(str(p.id), float(p.score)) for p in res.points]

    def close(self):
        self.client.close()