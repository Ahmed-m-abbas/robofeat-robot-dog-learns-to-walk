"""Train the dog with PPO (reinforcement learning) in plain numpy.

python code/train_rooms.py NAME --minutes 10 [--start brain.npz] [--set room=2 w.go=2] [--mix 2,3,4,5]
Writes simulation/out/brains/NAME.npz (latest), NAME_<attempts>.npz (snapshots) and NAME.log
"""
import argparse, ctypes, json, os, subprocess, sys, time
from multiprocessing.connection import Listener
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[1]; OUT = HERE / "simulation/out/brains"
WEBOTS = next((p for p in (Path(os.environ.get("WEBOTS", "-")), Path(os.environ.get("LOCALAPPDATA", ".")) / "Programs/Webots/msys64/ucrt64/bin/webots.exe",
                          Path("C:/Program Files/Webots/msys64/ucrt64/bin/webots.exe")) if p.is_file()), None)      # or set WEBOTS to your webots.exe
CFG = {"room": 1, "spread": 0.3, "turn": .3, "side": .1, "vmax": 1.0, "steps": 400, "fall_ends": True, "noise": True, "hard": 1.0, "mid": False,
       "w": {"face": 0.2, "go": 2.0, "alive": .1, "still": 0.0, "tilt": 1.0, "jerk": .01, "fast": .0004, "low": 4.0, "win": 40.0, "fall": 5.0}}
H, NOBS, NACT = 96, 64, 12


def fresh(rng):
    p = {}
    for tag, last in (("", NACT), ("v", 1)):
        for k, (a, b, g) in enumerate(((NOBS, H, 1), (H, H, 1), (H, last, .01 if not tag else 1))):
            q = np.linalg.qr(rng.normal(size=(max(a, b), max(a, b))))[0][:a, :b]
            p[f"{tag}W{k}"], p[f"{tag}b{k}"] = q * g, np.zeros(b)
    p["ls"] = np.full(NACT, -.5)
    return p


def forward(p, x, tag=""):
    h0 = np.tanh(x @ p[tag + "W0"] + p[tag + "b0"]); h1 = np.tanh(h0 @ p[tag + "W1"] + p[tag + "b1"])
    return h1 @ p[tag + "W2"] + p[tag + "b2"], (x, h0, h1)


def backward(p, cache, d, g, tag=""):
    x, h0, h1 = cache
    g[tag + "W2"], g[tag + "b2"] = h1.T @ d, d.sum(0)
    d = (d @ p[tag + "W2"].T) * (1 - h1 ** 2); g[tag + "W1"], g[tag + "b1"] = h0.T @ d, d.sum(0)
    d = (d @ p[tag + "W1"].T) * (1 - h0 ** 2); g[tag + "W0"], g[tag + "b0"] = x.T @ d, d.sum(0)


# the same moment seen in a mirror: left and right legs change places
_leg = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]; _s = [-1, 1, 1] * 4
MIRROR_O = np.array(_leg + [12 + k for k in _leg] + list(range(24, 36)) + [36 + k for k in _leg] + [49, 48, 51, 50, 53, 52, 55, 54, 56, 57, 58, 59, 61, 60, 63, 62])
SIGN_O = np.array(_s + _s + [1, -1, 1] + [-1, 1, -1] + [1, -1, 1] + [1, -1] + [1] + _s + [1] * 16, np.float32)
MIRROR_A, SIGN_A = np.array(_leg), np.array(_s, np.float32)


def logp(a, mu, ls):
    return -.5 * (((a - mu) / np.exp(ls)) ** 2).sum(1) - ls.sum() - .919 * a.shape[1]


class Trainer:
    def __init__(self, start, rng):
        self.rng = rng
        if start:
            d = np.load(start); self.p = {k: d[k] for k in d.files if k not in ("mu", "sd", "count", "attempts")}
            self.mu, self.var, self.count, self.attempts = d["mu"], d["sd"] ** 2, float(d["count"]), int(d["attempts"])
            more = NOBS - len(self.mu)                               # new senses start with no influence
            if more:
                self.mu, self.var = np.append(self.mu, np.zeros(more)), np.append(self.var, np.ones(more))
                for k in ("W0", "vW0"): self.p[k] = np.vstack([self.p[k], np.zeros((more, H))])
        else:
            self.p, self.mu, self.var, self.count, self.attempts = fresh(rng), np.zeros(NOBS), np.ones(NOBS), 1e-3, 0
        self.p = {k: v.astype(np.float32) for k, v in self.p.items()}
        self.m, self.s, self.n, self.lr = {k: 0 * v for k, v in self.p.items()}, {k: 0 * v for k, v in self.p.items()}, 0, 5e-4

    def net(self):
        return {**{k: v for k, v in self.p.items() if k[0] != "v"}, "mu": self.mu, "sd": np.sqrt(self.var) + 1e-2}

    def norm(self, o):
        return np.clip((o - self.mu) / (np.sqrt(self.var) + 1e-2), -8, 8).astype(np.float32)

    def adam(self, g):
        size = np.sqrt(sum(float((v ** 2).sum()) for v in g.values())); self.n += 1
        for k, v in g.items():
            v = v * min(1, 1 / (size + 1e-8))
            self.m[k] = .9 * self.m[k] + .1 * v; self.s[k] = .999 * self.s[k] + .001 * v * v
            self.p[k] = self.p[k] - (self.lr * self.m[k] / (1 - .9 ** self.n) / (np.sqrt(self.s[k] / (1 - .999 ** self.n)) + 1e-8)).astype(np.float32)

    def learn(self, data):
        X, A, ADV, RET = [], [], [], []
        for O, a, R, E, N, _ in data:
            x = self.norm(O); v, v2 = forward(self.p, x, "v")[0][:, 0], forward(self.p, self.norm(N), "v")[0][:, 0]
            adv, last = np.zeros(len(R), np.float32), 0.0
            for t in range(len(R) - 1, -1, -1):
                nxt = 0 if E[t] in (1, 2) else v2[t]                 # after a win or a fall nothing follows
                last = R[t] * .1 + .99 * nxt - v[t] + (0 if E[t] else .99 * .95 * last); adv[t] = last
            X.append(x); A.append(a); ADV.append(adv); RET.append(adv + v)
            m = self.norm(O[:, MIRROR_O] * SIGN_O); X.append(m); A.append(a[:, MIRROR_A] * SIGN_A); ADV.append(adv); RET.append(adv + v)
        X, A, ADV, RET = map(np.concatenate, (X, A, ADV, RET)); ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        old_mu, old_ls = forward(self.p, X)[0], self.p["ls"].copy(); old = logp(A, old_mu, old_ls)
        for _ in range(5):
            order = self.rng.permutation(len(X))
            for b in np.array_split(order, max(1, len(X) // 6000)):
                mu, cache = forward(self.p, X[b]); ls = self.p["ls"]; ratio = np.exp(logp(A[b], mu, ls) - old[b]); adv = ADV[b]
                use = ~(((ratio > 1.2) & (adv > 0)) | ((ratio < .8) & (adv < 0)))
                k = (-(ratio * adv * use) / len(b))[:, None]; z = (A[b] - mu) / np.exp(ls); g = {}
                backward(self.p, cache, k * z / np.exp(ls), g); g["ls"] = (k * (z ** 2 - 1)).sum(0) - .003
                v, cv = forward(self.p, X[b], "v"); backward(self.p, cv, (v - RET[b][:, None]) / len(b), g, "v")
                self.adam(g)
            mu = forward(self.p, X)[0]; ls = self.p["ls"]
            kl = float((ls - old_ls + (np.exp(2 * old_ls) + (old_mu - mu) ** 2) / (2 * np.exp(2 * ls)) - .5).sum(1).mean())
            if kl > .015: break
        self.p["ls"] = np.clip(self.p["ls"], -2.5, 0)
        self.lr = min(1e-3, self.lr * 1.2) if kl < .005 else max(3e-6, self.lr / 1.6) if kl > .012 else self.lr
        o = np.concatenate([d[0] for d in data]); n = len(o); tot = self.count + n; dm = o.mean(0) - self.mu
        self.count = min(self.count, 1e6); tot = self.count + n
        if True:                                         # the brain learns what a normal value is
            self.var = (self.var * self.count + o.var(0) * n + dm ** 2 * self.count * n / tot) / tot; self.mu = self.mu + dm * n / tot; self.count = tot
        return kl

    def save(self, f):
        np.savez(f, **self.p, mu=self.mu, sd=np.sqrt(self.var), count=self.count, attempts=self.attempts)


def workers(n, per, world, name, port, procs, seed=0):
    L = Listener(("127.0.0.1", port), backlog=n * per, authkey=b"dog")
    for k in range(n):
        env = {**os.environ, "SIM_PORT": str(port), "SIM_SEED": str(seed + k + 1), "SIM_OUT": str(OUT / f"{name}.err"), "OPENBLAS_NUM_THREADS": "1"}
        procs.append(subprocess.Popen([str(WEBOTS), "--batch", "--mode=fast", "--stdout", "--stderr", "--no-rendering", "--minimize", f"--port={port + 1 + k}",
                                       str(HERE / "simulation/worlds" / world)], env=env, stdout=open(OUT / f"{name}_{k}.txt", "w"), stderr=subprocess.STDOUT))
    L._listener._socket.settimeout(40)
    return [L.accept() for _ in range(n * per)]


def free_gb():
    class M(ctypes.Structure):
        _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in ("total", "free", "tp", "fp", "tv", "fv", "x")]
    m = M(); m.size = ctypes.sizeof(M); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.free / 2 ** 30


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("--minutes", type=float, default=1); ap.add_argument("--start")
    ap.add_argument("--set", nargs="*", default=[]); ap.add_argument("--world", default="rooms.wbt"); ap.add_argument("--worlds", type=int, default=5); ap.add_argument("--dogs", type=int, default=8)
    ap.add_argument("--steps", type=int, default=600); ap.add_argument("--port", type=int, default=15000); ap.add_argument("--until", type=float, default=2, help="stop when this share wins three times in a row"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mix", help="rooms practised together, e.g. 2,3,4,5,5"); ap.add_argument("--calm", type=float, help="randomness left at the end, e.g. 0.2")
    ap.add_argument("--lr", type=float, default=5e-4); ap.add_argument("--every", type=int, default=0, help="also keep a brain every N rounds")
    a = ap.parse_args(); cfg = json.loads(json.dumps(CFG))
    for s in a.set:
        k, v = s.split("="); d = cfg
        while "." in k: head, k = k.split(".", 1); d = d[head]
        if k not in d: raise SystemExit(f"unknown setting {k}")
        d[k] = json.loads(v)
    OUT.mkdir(parents=True, exist_ok=True); T = Trainer(a.start, np.random.default_rng(a.seed)); T.lr = a.lr; log = open(OUT / f"{a.name}.log", "a", buffering=1)
    links, procs = [], []
    try:
        links = workers(a.worlds, a.dogs, a.world, a.name, a.port, procs); mix = [int(k) for k in (a.mix or str(cfg["room"])).split(",")]
        cfgs = [{**cfg, "room": mix[k % len(mix)], "hard": (1.0, .6, 1.0, .8)[k // len(mix) % 4] if a.mix else (k % 8 + 1) / 8} for k in range(len(links))]
        wide = float(T.p["ls"].mean()); t0 = time.time(); steps = it = 0; mark = 0; good = 0
        T.save(OUT / f"{a.name}_{T.attempts:06d}.npz")
        while time.time() - t0 < a.minutes * 60:
            if a.calm: T.p["ls"] = np.minimum(T.p["ls"], wide + (np.log(a.calm) - wide) * min(1, (time.time() - t0) / (a.minutes * 60 * .8))).astype(np.float32)
            for l, c in zip(links, cfgs): l.send((T.net(), c, a.steps))
            data = [l.recv() for l in links]; t1 = time.time(); kl = T.learn(data); it += 1
            runs = [x for d in data for x in d[5]]; T.attempts += len(runs); steps += len(links) * a.steps
            won = np.mean([x[0] == 1 for x in runs] or [0]); good = good + 1 if won >= a.until else 0
            if it % 5 == 0: T.save(OUT / f"{a.name}.npz")
            if it % 10 == 1 or good == 3 or time.time() - t0 > a.minutes * 60:
                e = np.array([x[0] for x in runs] or [0]); line = (f"{time.time()-t0:6.0f}s it {it:4d} steps {steps/1e6:5.2f}M attempts {T.attempts:6d} won {np.mean(e==1):.2f} fell {np.mean(e==2):.2f}"
                    f" score {np.mean([x[1] for x in runs] or [0]):7.1f} time {np.mean([x[2] for x in runs] or [0]):4.1f}s left {np.mean([x[3] for x in runs] or [0]):4.2f}m kl {kl:.3f} std {np.exp(T.p['ls']).mean():.2f} learn {time.time()-t1:.2f}s hard {np.mean([x[0] == 1 for x in runs if x[5] == 1] or [0]):.2f} | full rooms "
                    + " ".join(f"{k}:{np.mean([x[0] == 1 for d, c in zip(data, cfgs) if c['room'] == k and c['hard'] == 1 for x in d[5]] or [0]):.2f}" for k in sorted(set(mix))) + f" free {free_gb():.1f} GB")
                print(line, flush=True); print(line, file=log)
            if T.attempts >= mark or a.every and it % a.every == 0: T.save(OUT / f"{a.name}_{T.attempts:06d}.npz"); mark = max(200, T.attempts * 1.4)
            if good == 3: break
            if free_gb() < 1.5: print("low memory: saved and stopped", flush=True); print("low memory: saved and stopped", file=log); break
        T.save(OUT / f"{a.name}.npz")
    finally:
        for l in links:
            try: l.send(None)
            except OSError: pass
        for p in procs:
            try: p.wait(5)
            except subprocess.TimeoutExpired: subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)   # only our own Webots


if __name__ == "__main__":
    main()
