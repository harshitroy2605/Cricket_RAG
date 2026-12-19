"""Copy the production index from the Qdrant server into a folder, for the container.

    docker compose up -d qdrant
    uv run python scripts/export_index.py            # -> data/index/

The production service reads this folder with Qdrant's on-disk mode (TU_QDRANT_PATH), so
no Qdrant server has to run in the cloud. Only the dense vectors are copied: the chosen
pipeline (config/pipeline.yml) uses dense search. The collection keeps its name, so the
service finds it exactly as in development.
"""

import argparse
import shutil
from pathlib import Path

import yaml
from qdrant_client import QdrantClient, models

from third_umpire.config import PROJECT_ROOT, get_settings
from third_umpire.rag.indexing import collection_name
from third_umpire.rag.indexing.qdrant import DENSE


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PROJECT_ROOT / "data" / "index"))
    out = Path(ap.parse_args().out)
    s = get_settings()
    cfg = yaml.safe_load(s.pipeline_config.read_text(encoding="utf-8"))
    name = collection_name(cfg["chunker"], cfg["embedder"], sorted(cfg.get("index_sparse", [])))
    src = QdrantClient(url=s.qdrant_url)
    if not src.collection_exists(name):
        raise SystemExit(f"collection {name} not on the server; build it first (Phase 4)")
    size = src.get_collection(name).config.params.vectors[DENSE].size

    if out.exists():
        shutil.rmtree(out)
    dst = QdrantClient(path=str(out))
    dst.create_collection(
        name,
        vectors_config={DENSE: models.VectorParams(size=size, distance=models.Distance.COSINE)},
    )
    offset, copied = None, 0
    while True:
        points, offset = src.scroll(
            name, limit=256, offset=offset, with_payload=True, with_vectors=[DENSE]
        )
        dst.upsert(
            name,
            [
                models.PointStruct(id=p.id, vector={DENSE: p.vector[DENSE]}, payload=p.payload)
                for p in points
            ],
        )
        copied += len(points)
        if offset is None:
            break
    total = src.count(name).count
    dst.close()
    assert copied == total, f"copied {copied} of {total} points"
    print(f"Copied {copied} points of '{name}' ({size}-dim dense) to {out}")


if __name__ == "__main__":
    main()
