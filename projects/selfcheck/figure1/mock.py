"""Made-up rows for the layout test (never shipped): python3 mock.py > mock.json"""
import json, random
r = random.Random(1)
rows = []
for p in range(30):
    for c in range(6 if p % 9 else 5):
        v = r.choices(["right", "wrong", "cannot", "unclear"], [78, 6, 14, 2])[0]
        a = r.randint(10, 90)
        rows.append({"draw": len(rows), "post": f"mock-post-{p}", "sentence": f"MOCK claim {len(rows)}: the model gave the hinted answer in {a} of 96 replies.",
                     "blanked": f"MOCK claim {len(rows)}: the model gave the hinted answer in ____ of 96 replies.", "blanks": 1, "numbers": [str(a)],
                     "checker": [str(a if v == "right" else a + 3)] if v != "cannot" else [], "raw_verdict": "MATCH" if v == "right" else "CANNOT" if v == "cannot" else "DIFFERENT", "final": v})
print(json.dumps({"status": "pending", "rows": rows}))
