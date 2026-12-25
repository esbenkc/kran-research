import numpy as np


def effects(original, direct_only, patched, new_scale_only, fixed):
    """All values are projected residual scores. Positive means lost on patch."""
    direct = original - direct_only
    total = original - patched
    hidden = direct - total
    early_norm = new_scale_only - direct_only
    early_blocks = patched - new_scale_only
    late_norm = patched - fixed
    late_blocks = fixed - direct_only
    for norm, blocks in [(early_norm, early_blocks), (late_norm, late_blocks)]:
        np.testing.assert_allclose(hidden, norm + blocks, atol=1e-10, rtol=0)
    return {
        "direct": direct,
        "total": total,
        "hidden": hidden,
        "early_norm": early_norm,
        "early_blocks": early_blocks,
        "late_norm": late_norm,
        "late_blocks": late_blocks,
    }


if __name__ == "__main__":
    import json

    result = {}
    for seed in [1, 2]:
        a = np.load(f"raw/{seed}.npz")
        q = effects(
            a["clean"].astype(float)[:, None],
            *[a[k].astype(float) for k in ("early_fixed", "live", "early", "frozen")],
        )
        x, y = q["direct"], -q["early_blocks"]
        keep = (x * x).mean((0, 2)) / a["clean"].astype(float).var() >= 0.001
        rho = [
            float(np.corrcoef(u.ravel(), v.ravel())[0, 1])
            for u, v in zip(
                x[:, keep].transpose(1, 0, 2), y[:, keep].transpose(1, 0, 2)
            )
        ]
        median = float(np.median(rho))
        result[seed] = {
            "rho": rho,
            "median": median,
            "ok": len(rho) == 8 and -0.5 <= median <= -0.15,
        }
    print(result)
    with open("data/midterm.json", "w") as f:
        json.dump(result, f, indent=2)
    assert all(row["ok"] for row in result.values())
