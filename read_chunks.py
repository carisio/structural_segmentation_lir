import json
import gzip
from pathlib import Path


def load_chunks(folder):
    files = [p for p in Path(folder).glob("*.jsonl.gz") if p.name[:-9].rsplit("_", 1)[-1].isdigit()]
    files.sort(key=lambda p: (p.name[:-9].rsplit("_", 1)[0], int(p.name[:-9].rsplit("_", 1)[1])))
    records = []
    for file in files:
        with gzip.open(file, "rt", encoding="utf-8") as f:
            records.extend(json.loads(line) for line in f)
    return records


# Exemplo:
# registros = load_chunks("normastcu/chunks/core_chunks_full_context")
