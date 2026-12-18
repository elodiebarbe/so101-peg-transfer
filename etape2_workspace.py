from pathlib import Path
import mujoco
import numpy as np
import matplotlib.pyplot as plt
from so101.fk import fk

SCENE = Path(__file__).resolve().parent.parent / "SO-ARM100" / "Simulation" / "SO101" / "scene.xml"
MEDIA = Path(__file__).resolve().parent / "media"   # dossier des images

N = 2000   # nombre de configurations tirées

def main():
    model = mujoco.MjModel.from_xml_path(str(SCENE))

    # tirage reproductible dans les limites des 5 articulations du bras
    rng = np.random.default_rng(0)
    low = model.jnt_range[:5, 0]
    high = model.jnt_range[:5, 1]

    # position du bout de pince pour chaque configuration
    points = np.array([fk(rng.uniform(low, high), model) for _ in range(N)])

    # distance à l'axe de la base (axe shoulder_pan), pour colorer les points
    pan = model.body("shoulder").pos
    reach = np.linalg.norm(points[:, :2] - pan[:2], axis=1)
    print("portée max :", round(reach.max() * 100, 1), "cm")
    print("hauteur : de", round(points[:, 2].min() * 100, 1), "à", round(points[:, 2].max() * 100, 1), "cm")

    fig, (ax_top, ax_side) = plt.subplots(1, 2, figsize=(12, 5.5))

    # vue de dessus (x, y)
    ax_top.scatter(points[:, 0], points[:, 1], c=reach, s=3, cmap="viridis")
    ax_top.plot(0, 0, "k^", ms=10, label="base")
    ax_top.set_title("vue de dessus")
    ax_top.set_xlabel("x (m)")
    ax_top.set_ylabel("y (m)")

    # vue de côté (x, z), avec le sol
    sc = ax_side.scatter(points[:, 0], points[:, 2], c=reach, s=3, cmap="viridis")
    ax_side.plot(0, 0, "k^", ms=10, label="base")
    ax_side.axhline(0, color="gray", lw=1, ls="--", label="table (z = 0)")
    ax_side.set_title("vue de côté")
    ax_side.set_xlabel("x (m)")
    ax_side.set_ylabel("z (m)")

    for ax in (ax_top, ax_side):
        ax.set_aspect("equal")   # même échelle sur les deux axes, sinon le nuage est déformé
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left")

    fig.colorbar(sc, ax=ax_side, label="distance à l'axe de la base (m)")
    fig.suptitle(f"Espace de travail du SO-101 : {N} configurations aléatoires (cinématique directe)")
    fig.tight_layout()

    MEDIA.mkdir(exist_ok=True)
    fig.savefig(MEDIA / "workspace.png", dpi=150)
    print("image sauvée dans", MEDIA / "workspace.png")
    plt.show()

if __name__ == "__main__":
    main()