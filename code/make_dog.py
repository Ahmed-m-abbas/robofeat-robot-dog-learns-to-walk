"""Make light training dogs from the Webots Spot: same joints, masses and motors, simple collision shapes, no pictures.

python code/make_dog.py N out.wbt    (Spot by Greg McKechnie, CC BY 4.0, changed by us)
"""
import os, re, sys
from pathlib import Path

CACHE = Path(os.environ["LOCALAPPDATA"]) / "Cyberbotics/Webots/cache/assets"


def proto(name):
    for f in CACHE.iterdir():
        if f.is_file() and f.stat().st_size < 400_000:
            t = f.read_text(encoding="utf-8", errors="ignore")
            if re.search(rf"^PROTO {name} \[", t, re.M):
                return t
    raise SystemExit(f"{name} is not in the Webots cache: open a world with Spot once")


def block(t, i):
    """End of the {...} or [...] that opens at or after i."""
    j = min(k for k in (t.find("{", i), t.find("[", i)) if k >= 0); d = 0
    for k in range(j, len(t)):
        d += t[k] in "{["; d -= t[k] in "}]"
        if d == 0:
            return k + 1


def drop(t, start):
    while m := re.search(start, t):
        t = t[:m.start()] + t[block(t, m.end() - 1):]
    return t


def leg(name, left):
    t = proto("SpotLeg"); t = t[t.index("Pose {", t.index("%>") if "%>" in t else 0):t.rindex("}")]
    sign = -1 if left else 1
    t = re.sub(r"%<=(.*?)>%", lambda m: str(eval(m[1].strip(), {"sign": sign, "legName": name, "scale": ""})) if "scale" not in m[1] else "1 1 1", t, flags=re.S)
    t = re.sub(r"'\"'|\"'", '"', t)
    t = drop(t, r"HingeJoint \{(?=\s*jointParameters HingeJointParameters \{\s*anchor \S+ -0\.29077)")     # piston, only for looks
    t = drop(t, r"(DEF \w+ )?Transform \{"); t = drop(t, r"(DEF \w+ )?Shape \{")
    s = sign
    new = {"forearm": f"""Group {{ children [
        Pose {{ translation {s*.001038} -0.271321 -0.225038 rotation -0.577349 -0.577352 0.57735 2.0944 children [ Cylinder {{ height 0.04 radius 0.035094 }} ] }}
        Pose {{ translation {s*.001038} -0.125 -0.14 rotation 1 0 0 0.86 children [ Box {{ size 0.03 0.28 0.03 }} ] }} ] }}""",
           "upperarm": f"Pose {{ translation {s*.117} -0.17 0.1 rotation 1 0 0 -0.52 children [ Box {{ size 0.055 0.34 0.07 }} ] }}"}
    out, i = "", 0
    for m in re.finditer(r"boundingObject (DEF \w+ )?(USE \w+|\w+ \{)", t):
        if m.start() < i: continue
        e = m.end() if "USE" in m[2] else block(t, m.end() - 1)
        near = re.findall(r'name "([^"]*)"', t[:m.start()])
        part = next((p for p in new if near and near[-1].endswith(p)), None)
        out += t[i:m.start()] + (f"boundingObject {new[part]}" if part else ""); i = e
    return out + t[i:]


def dog(k, x, y):
    legs = ""
    for name, px, pz, left in (("front left", .3635, .0118, 1), ("front right", .3635, .0118, 0), ("rear left", -.3084, .0117, 1), ("rear right", -.3084, .0117, 0)):
        l = leg(name, left).replace("translation IS translation", f"translation {px} 0 {pz}").replace(
            "rotation IS rotation", "rotation 0.57735 -0.577354 -0.577346 2.094389")
        l = re.sub(r"DEF (\w+) ", "", l)
        legs += re.sub(r'name "', f'name "{k} ', l) + "\n"
    return f"""DEF DOG{k} Solid {{ translation {x} {y} 0.624 name "dog {k}" children [
      GPS {{ name "{k} gps" }} InertialUnit {{ name "{k} imu" }} Gyro {{ name "{k} gyro" }}
      {legs} ]
    boundingObject Pose {{ translation 0.015 0 0.02 children [ Box {{ size 0.96 0.22 0.19 }} ] }}
    physics Physics {{ density -1 mass 14.40973585 centerOfMass [ 0.022374 0 0.02032 ] }} }}
"""


def world(n, gap=3.0):
    return f"""#VRML_SIM R2027a utf8
WorldInfo {{ basicTimeStep 10 }}
Viewpoint {{ position -6 0 3 orientation 0 1 0 0.35 }}
DEF FLOOR Solid {{ translation 0 0 -0.05 name "floor" children [ Shape {{ geometry DEF B Box {{ size 100 200 0.1 }} }} ] boundingObject USE B }}
Robot {{ name "trainer" controller "gym" supervisor TRUE children [
{"".join(dog(k, 0, (k - n / 2) * gap) for k in range(n))}] }}
"""


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(world(int(sys.argv[1])), encoding="utf-8")
