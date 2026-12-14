# SO-101 Peg Transfer

The SO-ARM101 (SO-101) is a fully open-source 6-axis robotic arm built for the Hugging Face LeRobot ecosystem. It provides a practical, low-cost platform for imitation learning, behavior cloning, and teleoperation data collection.

Peg transfer is a standard training exercise in laparoscopic surgery.

Goal: make the SO-101 perform a peg transfer, in simulation then on the real arm.

## Project status
- [ ] Phase 1 – Simulation (MuJoCo): step 1, setup
- [ ] Phase 2 – Real arm

## Installation

Tested on macOS (Apple Silicon), Python 3.12.

```bash
conda create -n rob python=3.12
conda activate rob
pip install -r requirements.txt
git clone https://github.com/TheRobotStudio/SO-ARM100.git
```

## Usage

```bash
mjpython etape1.py
```

A MuJoCo window opens with the SO-101 arm, moving its joints one at a time.

On macOS, `mjpython` is required to open the viewer.

## Repository structure
- `README.md`
- `requirements.txt`
- `.gitignore`

## Results
Coming soon.

## References

- [SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (Apache-2.0): SO-101 arm model and CAD
- [LeRobot](https://github.com/huggingface/lerobot): imitation learning framework (Hugging Face)
- [MuJoCo](https://mujoco.org): physics simulation engine
- [FLS](https://www.flsprogram.org): laparoscopic surgery training program, origin of the peg transfer task