"""Exit 0 iff every safetensors shard of a pinned repo revision is fully on disk (used by run1.sh before a build)."""
import json
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).parent))
from stream import REVS  # noqa: E402

repo = sys.argv[1]
try:
    p = Path(snapshot_download(repo, revision=REVS[repo], local_files_only=True))
    idx = p / "model.safetensors.index.json"
    files = set(json.loads(idx.read_text())["weight_map"].values()) if idx.exists() else {"model.safetensors"}
    ok = all((p / f).exists() and (p / f).resolve().stat().st_size > 0 for f in files)
except Exception as e:  # not downloaded yet
    print(repo, "missing:", e)
    ok = False
sys.exit(0 if ok else 1)
