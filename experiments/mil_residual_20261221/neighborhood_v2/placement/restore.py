"""Restore archived serialization metadata only after checking every member."""

import hashlib
import json
import zipfile
from pathlib import Path


def restore(name: str) -> None:
    path = Path(name) / "work/sensitivity/independent/response_data.pt"
    original = json.loads(
        Path("source.json" if name == "string" else "graph.json").read_text()
    )
    key = "response_data/.data/serialization_id"
    with zipfile.ZipFile(path) as z:
        current = {
            m.filename: [m.CRC, m.file_size, m.header_offset] for m in z.infolist()
        }
    assert current.keys() == original.keys() and all(
        current[k] == original[k] for k in current if k != key
    )
    tail = Path(name + ".tail").read_bytes()
    offset = path.stat().st_size - len(tail)
    assert offset >= original[key][2]
    with path.open("r+b") as f:
        f.seek(offset)
        f.write(tail)
    audit = json.loads(Path("audit.json").read_text())
    expected = json.loads(Path("expected.json").read_text())[name]
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == expected["sha256"]
    m = path.with_name("manifest.json")
    d = json.loads(m.read_text())
    d["files"]["response_data"]["sha256"] = expected["sha256"]
    m.write_text(json.dumps(d, indent=2))
    assert hashlib.sha256(m.read_bytes()).hexdigest() == expected["manifest"]
    audit[name].update(sha256=expected["sha256"], manifest=expected["manifest"])
    Path("audit.json").write_text(json.dumps(audit, indent=2))
    print("RESTORED", name, expected["sha256"])


if __name__ == "__main__":
    for variant in ["string", "graph"]:
        restore(variant)
