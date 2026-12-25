"""One brain learns the skills of several: each old brain is the teacher in its own room.

python code/combine.py NAME --teachers 1=r4.npz 2=r2.npz 3=r3.npz 4=r4.npz --rounds 8
First the teachers walk, then the pupil walks and the teachers say what they would have done.
"""
import argparse, subprocess, time
import numpy as np
import train_rooms as T

ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("--teachers", nargs="+"); ap.add_argument("--rounds", type=int, default=8)
ap.add_argument("--worlds", type=int, default=4); ap.add_argument("--port", type=int, default=18000); a = ap.parse_args()
rng = np.random.default_rng(1); teach = {int(k): T.Trainer(T.OUT / f, rng) for k, f in (t.split("=") for t in a.teachers)}
rooms = sorted(teach); pupil = T.Trainer(T.OUT / a.teachers[-1].split("=")[1], rng); pupil.attempts = max(t.attempts for t in teach.values())
links, procs, X, Y, V = [], [], [], [], []
try:
    links = T.workers(a.worlds, 8, "rooms.wbt", a.name, a.port, procs); t0 = time.time()
    # steps 600 like the teachers' own training
    cfgs = [{**T.CFG, "room": rooms[k % len(rooms)], "steps": 600, "hard": (1.0, .6, 1.0, .8)[k // len(rooms) % 4]} for k in range(len(links))]
    for it in range(a.rounds):
        for l, c in zip(links, cfgs):
            net = (teach[c["room"]] if it == 0 else pupil).net(); l.send(({**net, "ls": np.full(12, np.log(.3))}, c, 600))
        data = [l.recv() for l in links]
        for d, c in zip(data, cfgs):
            m = teach[c["room"]]; o = d[0]
            for ob in (o, o[:, T.MIRROR_O] * T.SIGN_O):
                x = m.norm(ob); X.append(ob); Y.append(T.forward(m.p, x)[0]); V.append(T.forward(m.p, x, "v")[0])
        O, y, v = map(np.concatenate, (X, Y, V)); O = O.astype(np.float32); y = np.clip(y, -3, 3)
        if it == 0: pupil.mu, pupil.var, pupil.count = O.mean(0), O.var(0) + 1e-4, 1e6
        x = pupil.norm(O); pupil.lr = 1e-3 if it < a.rounds - 1 else 3e-4; n = 0
        while n < 2500:
            for b in np.array_split(rng.permutation(len(x)), max(1, len(x) // 2000)):
                g = {}; mu, cv = T.forward(pupil.p, x[b]); T.backward(pupil.p, cv, (mu - y[b]) / len(b), g); err = float(((mu - y[b]) ** 2).mean())
                w, cw = T.forward(pupil.p, x[b], "v"); T.backward(pupil.p, cw, (w - v[b]) / len(b) * .1, g, "v"); g["ls"] = np.zeros(12, np.float32); pupil.adam(g); n += 1
        won = " ".join(f"{k}:{np.mean([z[0] == 1 for d, c in zip(data, cfgs) if c['room'] == k and c['hard'] == 1 for z in d[5]] or [0]):.2f}" for k in rooms)
        print(f"{time.time()-t0:4.0f}s round {it} {'teachers' if it == 0 else 'pupil'} walked, full rooms won {won} | copy error {err:.4f} | free {T.free_gb():.1f} GB", flush=True)
    pupil.p["ls"] = np.full(12, np.log(.3), np.float32); pupil.save(T.OUT / f"{a.name}.npz")
finally:
    for l in links:
        try: l.send(None)
        except OSError: pass
    for p in procs:
        try: p.wait(5)
        except subprocess.TimeoutExpired: subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
