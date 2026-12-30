# ÉTAPE 3

import sys
import time # module de gestion du temps
from pathlib import Path # module de gestion de chemins de fichiers
import mujoco
import numpy as np
from so101.fk import fk
from so101.ik import ik_restarts
from so101.trajectory import quintic

SCENE = Path(__file__).resolve().parent.parent / "SO-ARM100" / "Simulation" / "SO101" / "scene.xml"


def main(use_viewer=True) : # par défaut, on ouvre le viewer
    
    # chargement du modèle
    model = mujoco.MjModel.from_xml_path(str(SCENE)) # importe la structure fixe (orme et masses des segments, articulations et leurs limites, moteurs, le sol, le pas de temps...)
    data = mujoco.MjData(model) # initialise angles (qpos), vitesses (qvel), consignes (ctrl), temps et tout ce qui en découle (positions dans l'espace, contacts, forces)
    mujoco.mj_forward(model, data) # prend l'état actuel (angles, vitesses) et calcule tout ce qui s'en déduit à cet instant : position de chaque segment, contacts, forces, accélérations
    
    # infos du modèle chargé
    print("model loaded")
    print("actuators :", model.nu) # nb d'actionneurs
    print("dof:", model.nv) # nb de degrés de liberté
    print("timestep:", model.opt.timestep)
    
    viewer = None
    if use_viewer:
        from mujoco import viewer as mj_viewer  # import que si avec fenetre
        viewer = mj_viewer.launch_passive(model, data)
    

    results = []
    target = (0.25, 0.1, 0.15)
    rng = np.random.default_rng(0)
    T = 3
    t0 = data.time
    q0 = data.qpos[:5].copy()
    qf = ik_restarts(target, model, rng)[0]

    while data.time - t0 < T:
        start = time.time()
        data.ctrl[:5] = quintic(q0, qf, T, data.time - t0)
        mujoco.mj_step(model, data)


        if viewer is not None:
            if not viewer.is_running():  # fenetre fermee 
                return results
            viewer.sync() # actualise le viewer avec les nouvelles données
            # on attend pour que la simulation tourne en temps reel
            remaining = model.opt.timestep - (time.time() - start)
            if remaining > 0:
                time.sleep(remaining)

    
    # position finale de la pince (x, y, z) en mètres
    gripper_pos = data.site("gripperframe").xpos
    print("done. final gripper position:", np.round(gripper_pos, 3), "m")
    print("error position:", np.round(np.linalg.norm((gripper_pos - target)*1000), 3), "mm")
    if viewer is not None:
        viewer.close()
    return results


if __name__ == "__main__":
    # sans fenêtre si on a tapé --no-viewer dans la commande
    if "--no-viewer" in sys.argv:
        main(use_viewer=False)
    else:
        main(use_viewer=True)