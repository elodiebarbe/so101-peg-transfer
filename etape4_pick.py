import sys
import time # module de gestion du temps
from pathlib import Path # module de gestion de chemins de fichiers
import mujoco
import numpy as np
from so101.fk import fk
from so101.ik import ik_down_restarts
from so101.trajectory import quintic

RESULTS = Path(__file__).resolve().parent / "results" 
SCENE = Path(__file__).resolve().parent / "models" / "scene_pick.xml"


def move_to(model, data, target, T):
    
    rng = np.random.default_rng(0)
    t0 = data.time
    q0 = data.qpos[:5].copy()
    qf = ik_down_restarts(target, model, rng)[0]

    while data.time - t0 < T:
        data.ctrl[:5] = quintic(q0, qf, T, data.time - t0)
        mujoco.mj_step(model, data)

    T_wait = 1
    t1 = data.time

    while data.time - t1 < T_wait :
        mujoco.mj_step(model, data)

def move_gripper(model, data, value, T):
    
    t0 = data.time
    q0 = data.qpos[5].copy()

    while data.time - t0 < T:
        data.ctrl[5] = quintic(q0, value, T, data.time - t0)
        mujoco.mj_step(model, data)
    
    T_wait = 1
    t1 = data.time

    while data.time - t1 < T_wait :
        mujoco.mj_step(model, data)


def main() :
    
    # chargement du modèle
    model = mujoco.MjModel.from_xml_path(str(SCENE)) # importe la structure fixe (orme et masses des segments, articulations et leurs limites, moteurs, le sol, le pas de temps...)
    data = mujoco.MjData(model) # initialise angles (qpos), vitesses (qvel), consignes (ctrl), temps et tout ce qui en découle (positions dans l'espace, contacts, forces)
    mujoco.mj_forward(model, data) # prend l'état actuel (angles, vitesses) et calcule tout ce qui s'en déduit à cet instant : position de chaque segment, contacts, forces, accélérations

    T = 3

    data.ctrl[5] = 1.0

    target = np.array([0.228, 0, 0.06])
    move_to(model, data, target, T)
    error = np.linalg.norm(target - data.site("gripperframe").xpos)
    print("target :",target,"error :", error)
    print("cube",data.body("cube").xpos)

    target = np.array([0.228, 0, 0.0125])
    move_to(model, data, target, T)
    error = np.linalg.norm(target - data.site("gripperframe").xpos)
    print("target :",target,"error :", error)
    print("cube",data.body("cube").xpos)

    T_gripper = 1
    value = 0.1
    move_gripper(model, data, value, T_gripper)

    target = np.array([0.228, 0, 0.06])
    move_to(model, data, target, T)
    error = np.linalg.norm(target - data.site("gripperframe").xpos)
    print("target :",target,"error :", error)
    print("cube",data.body("cube").xpos)
    
    
if __name__ == "__main__": 
    main()