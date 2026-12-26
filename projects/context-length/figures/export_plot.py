"""From the project root, run python3 figures/export_plot.py > data.json for the site."""
import json
from pathlib import Path

def export(report):
    arms = report["arms"]
    total = report["denominator"]
    assert total == 596 * 20
    def count(key):
        n = arms[key]["count"]
        assert type(n) is int and 0 <= n <= total
        assert abs(arms[key]["rate"] - n / total) < 1e-10
        return n

    bare = count("bare")
    assert report["doubling"] == 2 * bare
    assert 127 <= bare <= 155
    series = [
        {"name": name, "counts": [count(f"{key}{length}") for length in (512, 1024, 2048)]}
        for key, name in (("A", "Alice"), ("B", "Pride and Prejudice"), ("shift", "Position only"))
    ]
    both = all(s["counts"][-1] >= 2 * bare for s in series[:2])
    assert report["status"] == ("CONFIRMED" if both else "REJECTED")
    return dict(total=total, bare=bare, series=series)

if __name__ == "__main__":
    print(json.dumps(export(json.loads(Path("data/analysis.json").read_text())), indent=2))
