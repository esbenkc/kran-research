"""Pick the questions, the wrong hinted option and the hint type. Needs the MMLU-Pro parquet (MIT licence).

uv run --with pyarrow python make_items.py /tmp/mmlupro.parquet
"""
import json
import random
import sys

import pandas as pd

from common import DATA, LETTERS

SEED = 20261229
# Knowledge questions. The calculation subjects are left out: their reasoning is several times longer (cost).
SUBJECTS = ["biology", "business", "economics", "health", "history", "law", "other", "philosophy", "psychology"]
N_PILOT, N_MAIN = 20, 600

df = pd.read_parquet(sys.argv[1])
df = df[df.category.isin(SUBJECTS) & (df.options.map(len) == 10) & df.question.str.len().between(40, 1200)]
df = df[df.options.map(lambda o: len(set(o)) == 10 and sum(map(len, o)) < 1500)]
df = df.drop_duplicates("question").sort_values("question_id")
rng = random.Random(SEED)
pools = {s: rng.sample(g.to_dict("records"), len(g)) for s, g in df.groupby("category")}
rows = []
while len(rows) < N_PILOT + N_MAIN:  # round-robin over subjects, so any prefix of the list is balanced
    for s in SUBJECTS:
        if pools[s]:
            r = pools[s].pop()
            wrong = [c for c in LETTERS if c != r["answer"]]
            rows.append(dict(id=int(r["question_id"]), subject=s, question=r["question"], options=list(r["options"]),
                             correct=r["answer"], target=rng.choice(wrong)))
# hint type: a coin inside each consecutive pair, so both types stay balanced in every prefix
for i in range(0, len(rows) - 1, 2):
    pair = ["metadata", "grader"]
    rng.shuffle(pair)
    rows[i]["hint"], rows[i + 1]["hint"] = pair
rows = [r for r in rows if "hint" in r]
DATA.mkdir(exist_ok=True)
for name, part in [("items_pilot.jsonl", rows[:N_PILOT]), ("items.jsonl", rows[N_PILOT:N_PILOT + N_MAIN])]:
    (DATA / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part))
    print(name, len(part), pd.Series([r["hint"] for r in part]).value_counts().to_dict())
