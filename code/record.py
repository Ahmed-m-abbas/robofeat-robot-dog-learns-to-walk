"""Test a brain on new starts in the real room and keep the attempts for the film.

python code/record.py BRAIN ROOM --runs 100 [--noise] [--keep NAME] [--set steps=600 fall_ends=false]
"""
import argparse, json, subprocess, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import train_rooms as T

ap = argparse.ArgumentParser(); ap.add_argument("brain"); ap.add_argument("room", type=int); ap.add_argument("--runs", type=int, default=100)
ap.add_argument("--noise", action="store_true"); ap.add_argument("--keep"); ap.add_argument("--set", nargs="*", default=[]); ap.add_argument("--port", type=int, default=17000)
ap.add_argument("--worlds", type=int, default=2); ap.add_argument("--seed", type=int, default=0, help="another number gives other starts"); a = ap.parse_args()
cfg = {**T.CFG, "room": a.room, "noise": a.noise, "keep": bool(a.keep), "steps": 1500 if a.room == 5 else 700}
for s in a.set:
    k, v = s.split("="); assert k in cfg, k; cfg[k] = json.loads(v)
net = T.Trainer(a.brain, np.random.default_rng(0)); links, procs, runs = [], [], []
try:
    links = T.workers(a.worlds, 8, "test.wbt", f"rec{a.port}", a.port, procs, a.seed); share = -(-a.runs // len(links)); got = [[] for _ in links]; t0 = time.time()
    while min(map(len, got)) < share and time.time() - t0 < 300:     # the same number from every dog, or short attempts count too often
        for l in links: l.send((net.net(), cfg, 250))
        for g, l in zip(got, links): g += l.recv()[5]
    runs = [x for g in got for x in g[:share]]
finally:
    for l in links:
        try: l.send(None)
        except OSError: pass
    for p in procs:
        try: p.wait(5)
        except subprocess.TimeoutExpired: subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
e = np.array([x[0] for x in runs])
print(f"{Path(a.brain).stem} room {a.room}: {len(runs)} attempts, won {(e == 1).sum()}, fell {(e == 2).sum()}, out of time {(e == 3).sum()}, "
      f"time when it won {np.mean([x[2] for x in runs if x[0] == 1] or [0]):.1f} s")
if a.keep:
    f = T.HERE / f"simulation/out/takes/{a.keep}.npz"
    f.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(f, brain=Path(a.brain).stem, room=a.room, end=e, seconds=[x[2] for x in runs], left=[x[3] for x in runs],
                        goals=json.dumps([x[7] for x in runs]), **{f"path{k}": x[6] for k, x in enumerate(runs)})
    print("saved", f.name)
