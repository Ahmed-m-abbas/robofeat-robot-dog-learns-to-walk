"""One dog in one Webots. Gets a brain from code/train.py, walks, and sends back what happened."""
import os, sys, traceback
from multiprocessing.connection import Client
import numpy as np
from controller import Supervisor

DT, r = 20, Supervisor()
LEGS = ("front left", "front right", "rear left", "rear right")
JOINTS = ("shoulder abduction", "shoulder rotation", "elbow")
HOME = np.array([0, -0.23, 0.388] * 4)                          # standing pose, body about 50 cm high
SCALE = np.array([0.2, 0.45, 0.45] * 4)
LOW, HIGH = np.array([-.55, -1.6, -.4] * 4), np.array([.45, 1.6, 1.5] * 4)
motors = [r.getDevice(f"{l} {j} motor") for l in LEGS for j in JOINTS]
sensors = [r.getDevice(f"{l} {j} sensor") for l in LEGS for j in JOINTS]
joints = [r.getFromDevice(m._tag if hasattr(m, '_tag') else m.tag).getParentNode() for m in motors]
me = r.getSelf(); LANE = me.getPosition()[1]; where, turn = me.getField("translation"), me.getField("rotation")
gps, imu, gyro = (r.getDevice(n) for n in ("gps", "imu", "gyro"))
for s in sensors + [gps, imu, gyro]:
    s.enable(DT)


def body():
    """Place, turning matrix and turning speed from the dog's own sensors (asking the supervisor is slow)."""
    x, y, z, w = imu.getQuaternion()
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return np.array(gps.getValues()) - [0, LANE, 0], R, np.array(gyro.getValues())




def plan(kind, HARD):
    """The room as boxes (kind, x, y, z of the middle, length, width, height) and its buttons."""
    g, out, goals = np.random.default_rng(7), [], []

    def rubble(x0, n):
        for k in range(n):
            for s in range(4):
                h = float(g.uniform(.02, .10)) * HARD
                out.append(("floor", x0 + .3 * k, -.9 + .6 * s, h / 2, .3, .6, h))

    def beam(x):
        low = .66 - .20 * HARD                                      # 46 cm in the real room, standing height is about 60
        out.append(("beam", x, 0, low + .06, .12, 2.6, .12))
        for y in (-1.3, 1.3):
            out.append(("wall", x, y, .4, .12, .12, .8))

    def walls(x):
        reach = .2 + .8 * HARD                                      # how far the wall blocks the straight way
        out.append(("wall", x, (reach - 2) / 2, .4, .12, 2 + reach, .8))
        out.append(("wall", x + 1.8, (2 - reach) / 2, .4, .12, 2 + reach, .8))
        goals.extend([(x, reach + .75), (x + 1.8, -reach - .75)])
    if kind == 2: rubble(1.0, 9); goals.append((4.4, 0))
    if kind == 3: beam(1.6); beam(3.0); goals.append((4.4, 0))
    if kind == 4: walls(1.5); goals.append((4.9, 0))
    if kind == 5: rubble(1.0, 6); beam(3.6); goals.append((4.6, 0)); walls(5.6); goals.append((9.0, 0))
    if not goals: goals.append((4.0, 0))
    return out, goals


class Room:
    """Boxes, buttons, what the dog feels, and the rewards (cfg from the trainer)."""
    def __init__(self, cfg, rng):
        self.cfg, self.rng = cfg, rng
        self.boxes, self.goals = plan(cfg["room"], cfg["hard"]); self.none = np.zeros((0, 6))
        pick = lambda kind: np.array([b[1:] for b in self.boxes if b[0] == kind]) if any(b[0] == kind for b in self.boxes) else self.none
        self.floor, self.walls, self.beams = pick("floor"), pick("wall"), pick("beam")
        root = r.getRoot().getField("children")
        for k, (kind, x, y, z, l, w, h) in enumerate(self.boxes):
            root.importMFNodeFromString(-1, f'Solid {{ translation {x} {y + LANE} {z} name "{r.getName()} box {k}" children [ Shape {{ geometry Box {{ size {l} {w} {h} }} }} ] boundingObject Box {{ size {l} {w} {h} }} }}')

    def reset(self):
        c, g = self.cfg, self.rng
        a = g.uniform(-c["turn"], c["turn"])
        x0, self.n = [(0, 0), (0, 0), (2.9, 0), (4.6, 1)][g.integers(4)] if c["mid"] and c["room"] == 5 else (0, 0)   # practice may start half way
        where.setSFVec3f([x0, LANE, 0.545]); turn.setSFRotation([0, 0, 1, a])
        q = np.clip(HOME + g.normal(0, .03, 12), LOW, HIGH)
        for j, m, v in zip(joints, motors, q):
            j.setJointPosition(float(v), 1); m.setPosition(float(v))
        me.resetPhysics()
        self.aim_at = [np.array([x, y + g.uniform(-c["side"], c["side"])]) for x, y in self.goals]
        if c["room"] == 1:
            b = g.uniform(-c["spread"], c["spread"]); self.aim_at = [4 * np.array([np.cos(b), np.sin(b)])]
        self.last, self.old, self.t, self.p = np.zeros(12), q, 0, np.array([x0, 0, .5])
        r.step(DT)
        return self.look()

    def feel(self, p, R):
        """16 numbers: ground height at 8 places, free height above at 3, free way in 5 directions."""
        yaw = np.arctan2(R[1, 0], R[0, 0]); co, si = np.cos(yaw), np.sin(yaw)
        fx, fy = np.repeat([.2, .4, .6, .85], 2), np.tile([.17, -.17], 4)
        x, y = p[0] + co * fx - si * fy, p[1] + si * fx + co * fy
        ground = np.zeros(8)
        if len(self.floor):
            f = self.floor; on = (abs(x[:, None] - f[:, 0]) < f[:, 3] / 2) & (abs(y[:, None] - f[:, 1]) < f[:, 4] / 2)
            ground = (on * (f[:, 2] + f[:, 5] / 2)).max(1)
        over = np.ones(3)
        for bx, by, bz, l, w, h in self.beams:
            for i, d in enumerate((.1, .6, 1.1)):
                if abs(p[0] + co * d - bx) < .3 and abs(p[1] + si * d - by) < w / 2: over[i] = min(over[i], (bz - h / 2) - .4)
        free = np.full(5, 2.0)
        if len(self.walls):
            W = self.walls; lo, hi = W[:, :2] - W[:, 3:5] / 2, W[:, :2] + W[:, 3:5] / 2
            for i, a in enumerate((0, .7, -.7, 1.57, -1.57)):
                d = np.array([np.cos(yaw + a), np.sin(yaw + a)]); d = np.where(abs(d) < 1e-6, 1e-6, d)
                t1, t2 = (lo - p[:2]) / d, (hi - p[:2]) / d; a0, a1 = np.minimum(t1, t2).max(1), np.maximum(t1, t2).min(1)
                ok = (a1 > np.maximum(a0, 0)); free[i] = min(2.0, max(0, a0[ok].min())) if ok.any() else 2.0
        self.ground = float(ground[:2].mean())
        return np.concatenate([(ground - p[2] + .5) * 5, over * 2, free / 2])

    def look(self):
        q = np.array([s.getValue() for s in sensors]); q = np.where(np.isfinite(q), q, HOME)
        p, R, spin = body(); v = (p - self.p) / (DT / 1000) if self.t else np.zeros(3)
        to = self.aim_at[self.n] - p[:2]; self.dist = float(np.hypot(*to)); d = to / max(self.dist, 1e-6)
        self.p, self.R, self.up, self.speed, self.qd, self.q = p, R, R[2, 2], float(v[:2] @ d), (q - self.old) / (DT / 1000), q; self.old = q
        aim = R.T @ np.array([d[0], d[1], 0]); self.face = aim[0]
        return np.concatenate([q - HOME, self.qd * .1, R[2], spin * .25, R.T @ v, aim[:2],
                               [min(self.dist, 3) / 3], self.last, self.feel(p, R)]).astype(np.float32)

    def act(self, a):
        c = self.cfg; a = np.clip(a, -3, 3)
        for m, v in zip(motors, np.clip(HOME + SCALE * a, LOW, HIGH)):
            m.setPosition(float(v))
        self.t += 1; r.step(DT)
        before = self.last; self.last = a; o = self.look(); w = c["w"]
        duck = any(abs(self.p[0] - b[0]) < .9 for b in self.beams)
        rew = (w["go"] * min(self.speed, c["vmax"]) - w["still"] * (abs(self.speed) < .1) + w["alive"] + w["face"] * self.face - w["tilt"] * (1 - self.up) - w["jerk"] * float(((a - before) ** 2).sum())
               - w["fast"] * float((self.qd ** 2).sum()) - (0 if duck else w["low"] * max(0, .42 + self.ground - self.p[2])))
        fell = self.up < .4 or self.p[2] < (.16 if duck else .24)
        end = 0
        if self.dist < .35:
            rew += w["win"]; self.n += 1
            if self.n == len(self.goals): end = 1; self.n -= 1
        if not end:
            if fell and c["fall_ends"]: rew -= w["fall"]; end = 2
            elif self.t >= c["steps"]: end = 3
        return o, rew, end, fell


def think(net, o):
    x = np.clip((o - net["mu"]) / net["sd"], -8, 8)
    x = np.tanh(x @ net["W0"] + net["b0"]); x = np.tanh(x @ net["W1"] + net["b1"])
    return x @ net["W2"] + net["b2"]


def pose(room):
    """Place, turning (quaternion) and the 12 joints at one moment, plus which button is next."""
    return [*room.p, *imu.getQuaternion(), *room.q, room.n]


def main():
    link = Client(("127.0.0.1", int(os.environ["SIM_PORT"])), authkey=b"dog"); rng = np.random.default_rng([int(os.environ["SIM_SEED"]), int(r.getName().split()[1])])
    r.step(DT); room = o = None; total = 0.0; path = []
    while True:
        msg = link.recv()
        if msg is None:
            break
        net, cfg, n = msg
        if room is None or cfg != room.cfg:
            room = Room(cfg, rng); o = None
        O, A, R, E, N, runs = [], [], [], [], [], []
        std = np.exp(net["ls"])
        for _ in range(n):                                       # exactly n steps, or dogs in one world wait for each other
            if o is None:
                o = room.reset(); total = 0.0; path = [pose(room)]; continue
            a = think(net, o) + (std * rng.normal(size=12) if cfg["noise"] else 0)
            o2, rew, end, fell = room.act(a); total += rew
            O.append(o); A.append(a); R.append(rew); E.append(end); N.append(o2); o = o2; path.append(pose(room))
            if end:
                runs.append((end, total, room.t * DT / 1000, room.dist, float(room.p[0]), cfg["hard"], np.array(path, np.float32) if cfg.get("keep") else None, [list(map(float, g)) for g in room.aim_at])); o = None
        link.send((np.array(O, np.float32), np.array(A, np.float32), np.array(R, np.float32), np.array(E, np.int8), np.array(N, np.float32), runs))


try:
    main()
except (EOFError, ConnectionError):
    pass
except Exception:
    with open(os.environ["SIM_OUT"], "a") as f:
        traceback.print_exc(file=f)
r.simulationQuit(0); r.step(DT)
