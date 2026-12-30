import sys
import time # module de gestion du temps
from pathlib import Path # module de gestion de chemins de fichiers
import mujoco
import numpy as np
from so101.fk import fk
from so101.ik import ik_down_restarts
from so101.trajectory import quintic

RESULTS = Path(__file__).resolve().parent / "results" 
SCENE = Path(__file__).resolve().parent.parent / "SO-ARM100" / "Simulation" / "SO101" / "scene.xml"


def main() :
    
    # chargement du modèle
    model = mujoco.MjModel.from_xml_path(str(SCENE)) # importe la structure fixe (orme et masses des segments, articulations et leurs limites, moteurs, le sol, le pas de temps...)
    data = mujoco.MjData(model) # initialise angles (qpos), vitesses (qvel), consignes (ctrl), temps et tout ce qui en découle (positions dans l'espace, contacts, forces)
    mujoco.mj_forward(model, data) # prend l'état actuel (angles, vitesses) et calcule tout ce qui s'en déduit à cet instant : position de chaque segment, contacts, forces, accélérations

    target = np.array([0.19, 0.135, 0.05]) # 6 cm de haut, au-dessus du cube
    rng = np.random.default_rng(0)
    q, n_iter = ik_down_restarts(target, model, rng)
    data.qpos[:5] = q

    mujoco.mj_forward(model, data)
    print(np.round(data.site("gripperframe").xmat.reshape(3, 3), 2))
    print(np.round(data.site("gripperframe").xpos, 3))

if __name__ == "__main__": 
    main()