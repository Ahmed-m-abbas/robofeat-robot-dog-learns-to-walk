"""Watch Biscuit. Change ROOM, press Reset, press Play."""
from pathlib import Path
import numpy as np
ROOM = 5                       # 1 flat, 2 tiles, 3 beams, 4 walls, 5 everything
BRAIN = "mix.npz"              # any file in simulation/out/brains

src = (Path(__file__).parents[1] / "roomer/roomer.py").read_text(encoding="utf-8")
exec(src[:src.index("def main():")])          # the same body, senses and rooms as in training
d = np.load(Path(__file__).parents[2] / "out/brains" / BRAIN)
net = {k: d[k] for k in d.files}; net["sd"] = d["sd"] + 1e-2
cfg = {"room": ROOM, "hard": 1.0, "mid": False, "spread": .3, "turn": .3, "side": .1, "vmax": 1.0, "steps": 1500, "fall_ends": True,
       "w": dict(go=0, still=0, alive=0, face=0, tilt=0, jerk=0, fast=0, low=0, win=0, fall=0)}
r.step(DT); room = Room(cfg, np.random.default_rng()); root = r.getRoot().getField("children"); lamps = []
for k, (x, y) in enumerate(room.goals):
    root.importMFNodeFromString(-1, f'DEF B{k} Solid {{ translation {x} {y + LANE} 0.01 name "button {k}" children [ Shape {{ appearance PBRAppearance {{ baseColor 1 0 0 roughness .4 metalness 0 }} geometry Cylinder {{ radius 0.3 height 0.03 }} }} ] }}')
won = tries = 0
while True:
    o = room.reset(); end = 0
    for k, (x, y) in enumerate(room.aim_at): r.getFromDef(f"B{k}").getField("translation").setSFVec3f([float(x), float(y) + LANE, .01])
    while not end: o, _, end, _ = room.act(think(net, o))
    tries += 1; won += end == 1
    print(f"attempt {tries}: {('', 'made it', 'fell', 'out of time')[end]} after {room.t * DT / 1000:.1f} s   ({won} of {tries})", flush=True)
