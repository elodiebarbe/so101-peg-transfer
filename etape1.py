# ÉTAPE 1 : objectif de cette étape : faire bouger chaque articulation successivement 


import sys
import time # module de gestion du temps
from pathlib import Path # module de gestion de chemins de fichiers
import mujoco
import numpy as np

SCENE = Path(__file__).resolve().parent.parent / "SO-ARM100" / "Simulation" / "SO101" / "scene.xml"

DURATION = 4.0 #en s
AMPLITUDE = 0.3 #30%

def target_angle(t, lower, upper) : # fonction qui donne la consigne d'angle
    s = np.sin(2 * np.pi * t / DURATION)
    if s>=0 : # la condition permet de gérer l'asymétrie de la plage de valeur de l'angle 
        return AMPLITUDE*s*upper
    else :
        return -AMPLITUDE*s*lower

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
    for i in range(model.nu): # parcourt tous les actionneurs
        name = model.actuator(i).name # nom de l'actionneur défini dans le fichier XML
        lower, upper = model.actuator_ctrlrange[i]
        jnt = model.actuator_trnid[i, 0] # articulation pilotée par le moteur i
        adr = model.jnt_qposadr[jnt] # indice de son angle dans qpos
        
        print(name, ": from", round(lower, 2), "to", round(upper, 2), "rad")
        max_error = 0.0
        t0 = data.time

        while data.time - t0 < DURATION:
            start = time.time()

            data.ctrl[i] = target_angle(data.time - t0, lower, upper)  # angle vise, en radians
            mujoco.mj_step(model, data)
            max_error = max(max_error, abs(data.qpos[adr] - data.ctrl[i]))

            if viewer is not None:
                if not viewer.is_running():  # fenetre fermee 
                    return results
                viewer.sync() # actualise le viewer avec les nouvelles données
                
                # on attend pour que la simulation tourne en temps reel
                remaining = model.opt.timestep - (time.time() - start)
                if remaining > 0:
                    time.sleep(remaining)

        data.ctrl[i] = 0.0 # remet le moteur au repos avant le suivant
        results.append((name, max_error))

        # écart max entre angle visé et angle atteint, en degrés
        max_error_deg = np.degrees(max_error)
        print("max error:", round(max_error_deg, 1), "deg")
    
    # position finale de la pince (x, y, z) en mètres
    gripper_pos = data.body("gripper").xpos
    print("done. final gripper position:", np.round(gripper_pos, 3), "m")
    if viewer is not None:
        viewer.close()
    return results


if __name__ == "__main__":
    # sans fenêtre si on a tapé --no-viewer dans la commande
    if "--no-viewer" in sys.argv:
        main(use_viewer=False)
    else:
        main(use_viewer=True)