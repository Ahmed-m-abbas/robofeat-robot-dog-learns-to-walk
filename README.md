# Robot Dog Learns to Walk

The code from the RoboFeat video **"This Robot Dog Taught Itself to Walk | Webots AI You Can Try"**.
A simulated robot dog, Biscuit, learns to walk through five rooms by trial and error (reinforcement learning, PPO) in the free simulator Webots. The learning code is plain Python with numpy.

## What you need
- Windows with 16 GB memory for training. Watching needs much less. (Webots also runs on Linux and macOS, but we only tested Windows.)
- Python 3 (tested with 3.13). Tick "Add python.exe to PATH". Then in a terminal: `pip install numpy`
- [Webots R2027a](https://cyberbotics.com)

## 1. Watch Biscuit (2 minutes)
1. Download this repository (Code, Download ZIP) and unzip it.
2. In Webots: File, Open World, `simulation/worlds/watch.wbt`. Press Play.
3. In `simulation/controllers/biscuit/biscuit.py`, change `ROOM` (1 to 5) or `BRAIN` (for example `"r4.npz"`, the brain that forgot the tiles). Save, press Reset, press Play.

The dog here is made of simple blocks: this is the light body that we used for training. In the video the full model follows exactly the same recorded movements.

## 2. Test a brain
```
python code/record.py simulation/out/brains/mix.npz 5 --runs 100 --seed 500
```
We got 50 of 112 in room 5. If Webots is not found, set the variable `WEBOTS` to your `webots.exe`.

## 3. Train your own dog
From zero, room 1 (about 10 minutes on a laptop with an i7-13620H):
```
python code/train_rooms.py mine1 --minutes 10 --worlds 4 --set room=1
```
The next room starts with the brain of the room before:
```
python code/train_rooms.py mine2 --minutes 13 --worlds 4 --start simulation/out/brains/mine1.npz --set room=2 steps=600
```
Do the same for rooms 3 and 4. Then put the skills together, and practise all rooms mixed:
```
python code/combine.py both --teachers 1=mine4.npz 2=mine2.npz 3=mine3.npz 4=mine4.npz
python code/train_rooms.py mix --minutes 30 --worlds 4 --mix 2,3,5,4,5,3,5 --calm 0.15 --start simulation/out/brains/both.npz --set steps=1200 mid=true w.alive=0 w.still=0.5 w.fall=15
```
Each Webots needs about 1 GB of memory. With less than 16 GB use `--worlds 2` and more minutes. Your result will not be exactly like ours: learning has luck in it.

## Change the rules
The rewards are at the top of `code/train_rooms.py` (`"w"`). For the dog that is allowed to fall:
```
python code/train_rooms.py wild --minutes 8 --worlds 4 --mix 1 --set steps=400 fall_ends=false w.alive=0 w.face=0 w.tilt=0 w.low=0 w.fall=0
```

## If it does not work
- `could not convert` or `No module named numpy`: Webots uses the `python` from your PATH. Install numpy for that one.
- The dog falls at once: `basicTimeStep` must be 10.
- "low memory: saved and stopped": close other programs or use fewer worlds.

## What is simplified
The dog gets its exact place and speed, the ground height near its feet and the distance to walls. It has no camera. Nothing here was tested on a real robot.

## Credits and licence
- The robot (joints, masses and sizes in `simulation/worlds/*.wbt`) comes from the Spot model by Greg McKechnie in Webots by Cyberbotics, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We changed it: simple collision shapes, no pictures, other colours.
- Spot is a robot by Boston Dynamics. This project is not made, sponsored or endorsed by Boston Dynamics or Cyberbotics.
