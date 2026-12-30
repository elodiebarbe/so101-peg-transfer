import sys
import time # module de gestion du temps
from pathlib import Path # module de gestion de chemins de fichiers
import mujoco
import numpy as np
from so101.fk import fk
from so101.ik import ik_restarts
from so101.trajectory import quintic

RESULTS = Path(__file__).resolve().parent / "results" 
SCENE = Path(__file__).resolve().parent.parent / "SO-ARM100" / "Simulation" / "SO101" / "scene.xml"


def move_to(model, data, target, T):
    
    rng = np.random.default_rng(0)
    t0 = data.time
    q0 = data.qpos[:5].copy()
    qf = ik_restarts(target, model, rng)[0]

    while data.time - t0 < T:
        data.ctrl[:5] = quintic(q0, qf, T, data.time - t0)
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
    rng = np.random.default_rng(0) # tirage reproductible
    low = model.jnt_range[:5, 0]
    high = model.jnt_range[:5, 1]
    n_test = 20

    errors = []
    targets = []
    rows = []
    i = 0

    while i < n_test :
        q = rng.uniform(low,high)
        target = fk(q, model)
        if np.linalg.norm(target[:2]) > 0.15 and target[2] > 0.05 : 
            i += 1
            move_to(model, data, target, T)
            targets.append(target)
            error = np.linalg.norm(target - data.site("gripperframe").xpos)
            errors.append(error)
            rows.append([*target, error * 1000])
            print("target :",target,"error :", error)
    
    print ("mean error: ",np.mean(errors)* 1000, "mm, max error: ", np.max(errors)* 1000, "mm")
    
    RESULTS.mkdir(exist_ok=True)
    np.savetxt(RESULTS / "trajectory_validation.csv", rows, delimiter=",",
               header="x, y, z, error_mm", comments="", fmt=["%.4f", "%.4f", "%.4f", "%.4f"])
    print("résultats sauvés dans", RESULTS / "trajectory_validation.csv")

if __name__ == "__main__": 
    main()