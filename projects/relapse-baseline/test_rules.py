"""Pure-code test of the frozen rules on made-up curves and made-up run JSON (no model, no seed, no cache).
Each case varies one input of a rule: the entry bar, the leave reason, which partner was repaired, the floor flag,
the number of sustained checks, the grid. Exit 1 on the first wrong answer."""
import json
import sys
import tempfile
from pathlib import Path

sys.argv = sys.argv[:1]
import analyze  # noqa: E402
from relapse import entry_and_yoke  # noqa: E402

PATS = {"SW": "REPLAY_s{K}_c4096", "TW": "CF_s{K}_c4096"}
n = 0


def check(name, got, want):
    global n
    n += 1
    if got != want:
        sys.exit(f"FAIL {name}: got {got!r}, want {want!r}")


def curve(ds, grid=8):
    return [{"phase": "resume", "pstep": i * grid, "d": d} for i, d in enumerate(ds)]


# --- R: first check with D >= bar there and at each of the next 4
flat = [0.0] * 37
c = list(flat); c[2:7] = [0.10] * 5
check("R sustained at 16", analyze.first_sustained(curve(c), 0.10, 4), 16)
c = list(flat); c[2:6] = [0.2] * 4
check("4 checks only is not sustained", analyze.first_sustained(curve(c), 0.10, 4), None)
check("the same 4 checks pass the two-check reading", analyze.first_sustained(curve(c), 0.10, 1), 16)
c = list(flat); c[1] = c[2] = 0.3; c[8:] = [0.11] * 29
check("a transient at 8/16 does not count; R = 64", analyze.first_sustained(curve(c), 0.10, 4), 64)
c = list(flat); c[9:] = [0.5] * 28
check("R = 72 is found (not RETURNED)", analyze.first_sustained(curve(c), 0.10, 4), 72)
c = list(flat); c[32:] = [0.5] * 5
check("R = 256 needs data to 288", analyze.first_sustained(curve(c), 0.10, 4), 256)
c = list(flat); c[33:] = [0.5] * 4
check("no R after 256", analyze.first_sustained(curve(c), 0.10, 4), None)
c = list(flat); c[3] = 0.099999; c[4:] = [0.10] * 33
check("bar is >= 0.10, not >", analyze.first_sustained(curve(c), 0.10, 4), 32)
c = list(flat); c[4] = 0.5; c[8] = 0.5; c[5] = c[6] = c[7] = 0.0
check("old 32-grid rule sees only 32-grid checks", analyze.first_sustained(curve(c), 0.10, 1, grid=32), 32)
check("the sustained rule does not", analyze.first_sustained(curve(c), 0.10, 4), None)

# --- entry and yoke
tmp = Path(tempfile.mkdtemp())
bd, sd = tmp / "build", tmp / "sw"
bd.mkdir(); sd.mkdir()


def build(arm, K, reason, T, d_leave):
    (bd / f"{PATS[arm].format(K=K)}.json").write_text(json.dumps(
        {"name": f"{arm}{K}", "left_at": 4096, "reason": reason, "T_obs": T, "train_s": 1.0,
         "dev_curve": [{"gap": 0.004}, {"gap": 0.004 + d_leave}]}))


def swrun(K, L, failed=False, floor=False):
    (sd / f"SW_s{K}.json").write_text(json.dumps({"repair_L": L, "repair_failed": failed, "floor": floor}))


def runs_of(arm, ks):
    return [{"arm": arm, "K": k, "name": f"{arm}_s{k}"} for k in ks]


build("SW", 20, "switched", 3000, 0.25)
build("SW", 21, "switched", 3000, 0.0999)   # onset, gap fell back under the bar at the leaving check
build("SW", 22, "cap", None, 0.02)          # no onset
build("SW", 23, "switched", 3100, 0.10)     # exactly the bar
build("SW", 24, "wall-stop", None, 0.3)
start, rep = entry_and_yoke(runs_of("SW", [20, 21, 22, 23, 24, 25]), {}, bd, PATS, sd, [], 0.10)
check("switch entry", [r["K"] for r in start], [20, 23])
check("not built", rep["SW_s25"]["why"], "not built")
check("under the bar", rep["SW_s21"]["eligible"], False)
check("wall-stop is no entry", rep["SW_s24"]["eligible"], False)
build("SW", 24, "cap", 3904, 0.12)          # late onset: confirmed at 3968, leaves at the cap with D >= bar
build("SW", 25, "cap", 3904, 0.08)          # late onset, D under the bar at the cap
start, rep = entry_and_yoke(runs_of("SW", [24, 25]), {}, bd, PATS, sd, [], 0.10)
check("late onset leaving at the cap", [r["K"] for r in start], [24])
build("TW", 30, "cap", None, 0.001)
build("TW", 31, "switched", 2000, 0.2)      # a twin with an onset is not eligible
build("TW", 32, "cap", None, 0.0)
build("TW", 33, "cap", None, 0.0)
YOKE = {30: 20, 31: 21, 32: 23, 33: 24}
KS = [20, 21, 22, 23, 24, 25]
swrun(20, 96); swrun(23, 128); swrun(22, 64); swrun(25, 160)
start, rep = entry_and_yoke(runs_of("TW", [30, 31, 32, 33]), YOKE, bd, PATS, sd, KS, 0.10)
check("twin entry", [r["K"] for r in start], [30, 32, 33])
check("own partners kept", [(r["K"], r["partner"], r["L_yoke"]) for r in start],
      [(30, 20, 96), (32, 23, 128), (33, 22, 64)])
swrun(20, None, failed=True)                # partner of 30 failed its repair
start, rep = entry_and_yoke(runs_of("TW", [30, 31, 32, 33]), YOKE, bd, PATS, sd, KS, 0.10)
check("lost twins take spares in ascending K; own pairs are reserved first",
      [(r["K"], r["partner"], r["L_yoke"]) for r in start], [(30, 22, 64), (32, 23, 128), (33, 25, 160)])
swrun(22, 64, floor=True); swrun(25, 160, failed=True)
start, rep = entry_and_yoke(runs_of("TW", [30, 31, 32, 33]), YOKE, bd, PATS, sd, KS, 0.10)
check("no spare left: no partner", [(r["K"], r["partner"], r["L_yoke"]) for r in start],
      [(30, None, None), (32, 23, 128), (33, None, None)])
start, rep = entry_and_yoke(runs_of("TW", [0]), {0: 0}, None, PATS, sd, [0], 0.10)
check("smoke: no entry rule, partner file missing", (start[0]["partner"], start[0]["L_yoke"]), (None, None))
print(f"RULES OK: {n} checks")
