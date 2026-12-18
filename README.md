# SO-101 Peg Transfer

The SO-ARM101 (SO-101) is a fully open-source 6-axis robotic arm built for the Hugging Face LeRobot ecosystem. It provides a practical, low-cost platform for imitation learning, behavior cloning, and teleoperation data collection.

Peg transfer is a standard training exercise in laparoscopic surgery.

Goal: make the SO-101 perform a peg transfer, in simulation then on the real arm.

## Project status
- [ ] Phase 1 – Simulation (MuJoCo)
    - Step 1: setup and joint control
    - Step 2: forward kinematics
- [ ] Phase 2 – Real arm

## Installation

Tested on macOS (Apple Silicon), Python 3.12.

```bash
conda create -n rob python=3.12
conda activate rob
pip install -r requirements.txt
git clone https://github.com/elodiebarbe/so101-peg-transfer.git
git clone https://github.com/TheRobotStudio/SO-ARM100.git # next to this repo, not inside 
cd so101-peg-transfer
pip install -r requirements.txt
```

## Usage

```bash
mjpython etape1.py # opens the viewer, moves each joint one at a time
python etape2.py # validates forward kinematics against MuJoCo (100 random configs)
python etape2_workspace.py # plots the reachable workspace (2000 random configs)
```

On macOS, `mjpython` is required to open the viewer.

## Repository structure
- `README.md`
- `requirements.txt`
- `.gitignore`
- `so101/fk.py`: forward kinematics (homogeneous transforms)
- `etape1.py`: setup and joint control in simulation
- `etape2.py`: forward kinematics validation
- `etape2_workspace.py`: workspace plot
- `results/`: numerical results (CSV)
- `media/`: figures and videos

## Results

### Forward kinematics

I implemented forward kinematics from scratch as a product of homogeneous transforms: for each link, a fixed transform (position + orientation from the MuJoCo model) followed by a rotation of the joint angle around its local z axis.

Validated against MuJoCo on 100 random joint configurations within the joint limits (results/fk_validation.csv) :
- mean position error : 1.1e-13 mm
- max position error : 2.3e-13 mm
The error is at machine precision: the implementation matches the simulator exactly.

## References

- [SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (Apache-2.0): SO-101 arm model and CAD
- [LeRobot](https://github.com/huggingface/lerobot): imitation learning framework (Hugging Face)
- [MuJoCo](https://mujoco.org): physics simulation engine
- [FLS](https://www.flsprogram.org): laparoscopic surgery training program, origin of the peg transfer task