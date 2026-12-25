"""python code/make_solo.py N out.wbt controller : every light dog is its own Robot."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent))
import re; from make_dog import dog, world
n, out, ctl = int(sys.argv[1]), sys.argv[2], sys.argv[3]
t = world(0); t = t[:t.index("Robot {")]
for k in range(n):
    d = dog(k, 0, (k - n / 2) * 10).replace(f"DEF DOG{k} Solid {{", f'DEF DOG{k} Robot {{ controller "{ctl}" supervisor TRUE', 1)
    t += re.sub(rf'name "{k} ', 'name "', d)
Path(out).write_text(t, encoding="utf-8")


def visible(t):
    """Training dogs have no pictures. For watching, draw their simple collision shapes."""
    from make_dog import block
    look = lambda c: f"appearance PBRAppearance {{ baseColor {c} roughness 0.5 metalness 0 }}"
    for part, c in (("forearm", ".1 .1 .11"), ("upperarm", ".93 .8 .58")):
        i = 0
        while m := re.compile(rf'\]\s*name "[^"]* {part}"').search(t, i):
            b = t.index("boundingObject ", m.end()) + 15; body = t[b:block(t, b)]
            pic = re.sub(r"(Cylinder|Box) \{[^}]*\}", lambda g: f"Shape {{ {look(c)} geometry {g[0]} }}", body)
            t = t[:m.start()] + pic + t[m.start():]; i = m.end() + len(pic)
    head = f"Pose {{ translation .015 0 .02 children [ Shape {{ {look('.93 .8 .58')} geometry Box {{ size .96 .22 .19 }} }} ] }} Pose {{ translation .3 0 .02 children [ Shape {{ {look('.85 .07 .07')} geometry Box {{ size .04 .23 .2 }} }} ] }}"
    return t.replace('GPS { name "gps" }', head + ' GPS { name "gps" }')


if "show" in sys.argv:
    t = visible(t).replace("Viewpoint { position -6 0 3 orientation 0 1 0 0.35 }", 'Viewpoint { position 4.2 -14 7.6 orientation -0.3163 0.3163 0.8944 1.6822 }\nBackground { skyColor [ 0.35 0.6 0.9 ] }\nDirectionalLight { ambientIntensity 1 direction 0.3 0.5 -1 intensity 2 castShadows TRUE }')
    t = t.replace("children [ Shape { geometry DEF B Box { size 100 200 0.1 } } ]", "children [ Shape { appearance PBRAppearance { baseColor .3 .5 .75 roughness .8 metalness 0 } geometry DEF B Box { size 100 200 0.1 } } ]")
    Path(out).write_text(t, encoding="utf-8")
