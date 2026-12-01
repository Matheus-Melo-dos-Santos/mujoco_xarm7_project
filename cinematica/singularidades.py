"""Parte C.2/C.3 — singularidades, mapa de manipulabilidade e elipsoides.

Singularidades do xArm7 (J geométrica 6×7):

1. **Cotovelo esticado (fronteira)** — q4 = q4* = π − atan(a3/d3) − atan(a4/d5)
   = π − atan(0.0525/0.293) − atan(0.0775/0.3425) ≈ 2.742 rad (157.1°).
   A distância ombro→punho é máxima (0.649 m), independe das demais juntas.
   Direção perdida: velocidade **radial** (ombro→punho) — o braço não consegue
   se esticar mais. Limita o espaço de trabalho.

2. **Alinhamento ombro + punho (interna)** — com q2 = 0 os eixos 1 e 3 ficam
   colineares (a redundância "some": só 6 eixos independentes restam); se,
   além disso, o braço estiver no plano (q3 = q5 = 0) e os eixos 1, 5 e 7
   concorrerem num ponto (ou forem paralelos, como em q = 0), o posto cai para 5.
   No mapa (q4, q6) com as demais juntas em 0 isso é uma **curva** dentro do
   espaço de trabalho. q = 0 está nela, mas ali a garra entra na bancada; a
   demo usa q4 = 1.0, q6 ≈ −0.168 (livre de colisão, TCP em (0.66, 0, 0.53) m). Direção perdida: velocidade **fora do plano do braço**
   combinada com rotação — o robô "gira em torno de si mesmo" sem mover a ferramenta.

    python cinematica/singularidades.py   → figuras/mapa_w_*.png, figuras/elipsoides.png
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from cinematica.fkine import fkine, frames  # noqa: E402
from cinematica.ikine import ikine  # noqa: E402
from cinematica.jacobiana import elipsoide_velocidade, jacobiana, manipulabilidade  # noqa: E402
from cinematica.robo import Q_HOME, Q_MAX, Q_MIN  # noqa: E402

FIG = ROOT / "figuras"
Q4_COTOVELO = np.pi - np.arctan2(0.0525, 0.293) - np.arctan2(0.0775, 0.3425)

# Configurações de referência (usadas também na demo do viewer)
Q_COTOVELO = np.array([0.0, 0.3, 0.0, Q4_COTOVELO, 0.0, 1.2, 0.0])     # fronteira


def q_interna(q4: float = 1.0) -> np.ndarray:
    """Ponto da curva singular interna (q2=q3=q5=0) para um dado q4: q6 que zera σ_min."""
    q6s = np.linspace(-0.6, 0.3, 9001)
    sm = [manipulabilidade(jacobiana(np.array([0, 0, 0, q4, 0, v, 0])))["sigma_min"] for v in q6s]
    return np.array([0.0, 0.0, 0.0, q4, 0.0, q6s[int(np.argmin(sm))], 0.0])


Q_INTERNA = q_interna(1.0)                                            # interna (sem colisão)


def direcao_perdida(q):
    """Vetor singular de saída associado a σ_min (direção [v; ω] que 'some')."""
    U, s, _ = np.linalg.svd(jacobiana(q))
    return s[-1], U[:, -1]


def tabela():
    print("Singularidades encontradas (σ_min da J 6×7):")
    for nome, q, tipo in (("cotovelo esticado", Q_COTOVELO, "fronteira"),
                          ("eixos 1‖3 e 1,5,7 concorrentes", Q_INTERNA, "interna"),
                          ("idem, q = 0 (garra colide c/ bancada)", np.zeros(7), "interna")):
        s, u = direcao_perdida(q)
        print(f"  {nome:38s} [{tipo:9s}] q={np.round(q, 3)}  σ_min={s:.2e}  "
              f"direção perdida v={np.round(u[:3], 2)} ω={np.round(u[3:], 2)}")
    print(f"  q4* (analítico) = π − atan(0.0525/0.293) − atan(0.0775/0.3425) = {Q4_COTOVELO:.4f} rad")


def mapa_juntas(plt):
    """w(q4, q6), demais juntas em 0 (q2=0 expõe a singularidade interna) e em home."""
    q4 = np.linspace(Q_MIN[3], Q_MAX[3], 101)
    q6 = np.linspace(Q_MIN[5], Q_MAX[5], 101)
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    for ax, base, titulo in ((axs[0], np.zeros(7), "demais juntas = 0 (q2=0: eixos 1 e 3 colineares)"),
                             (axs[1], Q_HOME, "demais juntas = home (q2=−0.247)")):
        W = np.zeros((len(q6), len(q4)))
        S = np.zeros_like(W)
        for i, b in enumerate(q6):
            for j, a in enumerate(q4):
                q = base.copy()
                q[3], q[5] = a, b
                m = manipulabilidade(jacobiana(q))
                W[i, j], S[i, j] = m["w"], m["sigma_min"]
        cs = ax.contourf(q4, q6, W, levels=30, cmap="viridis")
        ax.contour(q4, q6, S, levels=[0.01], colors="red", linewidths=1.8)
        ax.axvline(Q4_COTOVELO, color="white", ls="--", lw=1.5)
        ax.text(Q4_COTOVELO - 0.05, Q_MAX[5] - 0.25, "cotovelo esticado\n(fronteira)", color="white",
                ha="right", fontsize=9)
        ax.set_title(titulo, fontsize=10)
        ax.set_xlabel("q4 [rad]")
        fig.colorbar(cs, ax=ax, label="w = √det(JJᵀ)")
    axs[0].set_ylabel("q6 [rad]")
    axs[0].plot([], [], color="red", lw=1.8, label="σ_min < 0.01 (singular)")
    axs[0].legend(loc="lower left", fontsize=8)
    axs[0].plot(0, 0, "r*", ms=14)
    axs[0].annotate("q = 0\n(interna)", (0, 0), (0.5, -1.2), color="white", fontsize=9,
                    arrowprops=dict(color="white", arrowstyle="->"))
    axs[0].plot(Q_INTERNA[3], Q_INTERNA[5], "w*", ms=14)
    axs[0].annotate("demo interna\n(sem colisão)", (Q_INTERNA[3], Q_INTERNA[5]), (1.4, 0.6), color="white",
                    fontsize=9, arrowprops=dict(color="white", arrowstyle="->"))
    fig.suptitle("Mapa de manipulabilidade w(q4, q6) — xArm7", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "mapa_w_q4_q6.png", dpi=110)
    plt.close(fig)
    print("  figura: figuras/mapa_w_q4_q6.png")


def mapa_cartesiano(plt):
    """w no plano y=0 (x, z) com a garra para baixo, + trajetória do cenário 2."""
    R = np.array([[-1.0, 0, 0], [0, 1.0, 0], [0, 0, -1.0]])
    xs = np.linspace(0.15, 0.75, 41)
    zs = np.linspace(0.15, 0.65, 34)
    W = np.full((len(zs), len(xs)), np.nan)
    for i, z in enumerate(zs):
        q = Q_HOME.copy()
        for j, x in enumerate(xs):
            T = np.eye(4)
            T[:3, :3] = R
            T[:3, 3] = [x, 0, z]
            r = ikine(T, q0=q, restarts=0)
            if r.ok:
                q = r.q
                W[i, j] = manipulabilidade(jacobiana(q))["w"]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    cs = ax.contourf(xs, zs, W, levels=30, cmap="viridis")
    fig.colorbar(cs, ax=ax, label="w")
    csv = FIG / "cenario2_dls.csv"
    if csv.exists():
        d = np.genfromtxt(csv, delimiter=",", names=True)
        ax.plot(d["p_x"], d["p_z"], color="orange", lw=3, label="cenário 2 (DLS) — medido")
        ax.plot(d["p_d_x"], d["p_d_z"], "w--", lw=1.2, label="cenário 2 — desejado")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("z [m]")
    ax.set_title("w no plano y=0 com a garra para baixo (branco = inalcançável)\n"
                 "a borda direita é a singularidade do cotovelo esticado", fontsize=10)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "mapa_w_xz_cenario2.png", dpi=110)
    plt.close(fig)
    print("  figura: figuras/mapa_w_xz_cenario2.png")


def elipsoides(plt):
    """Elipsoides de velocidade linear (com orientação fixa) em 3 configurações."""
    confs = [
        ("bem condicionada", np.array([0.0, -0.3, 0.0, 1.6, 0.0, 1.9, 0.0])),
        ("intermediária", np.array([0.0, 0.2, 0.0, 2.35, 0.0, 1.6, 0.0])),
        ("próxima da singularidade\n(cotovelo quase esticado)", np.array([0.0, 0.3, 0.0, Q4_COTOVELO - 0.03, 0.0, 1.2, 0.0])),
    ]
    fig = plt.figure(figsize=(15, 5.5))
    u, v = np.mgrid[0:2 * np.pi:30j, 0:np.pi:15j]
    esfera = np.stack([np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)])
    for k, (nome, q) in enumerate(confs, start=1):
        ax = fig.add_subplot(1, 3, k, projection="3d")
        P = np.array([T[:3, 3] for T in frames(q)])
        ax.plot(P[:, 0], P[:, 1], P[:, 2], "o-", color="0.3", lw=3, ms=4)
        J = jacobiana(q)
        s, U = elipsoide_velocidade(J)
        m = manipulabilidade(J)
        esc = 0.25
        E = (U @ np.diag(s * esc) @ esfera.reshape(3, -1)).reshape(esfera.shape) + P[-1][:, None, None]
        ax.plot_surface(E[0], E[1], E[2], color="#1f77b4", alpha=0.45, lw=0)
        ax.set_title(f"{nome}\nw={m['w']:.4f}  σ_min={m['sigma_min']:.3f}  κ={m['kappa']:.0f}\n"
                     f"semi-eixos (×{esc}) = {np.round(s, 3)} m/s por rad/s", fontsize=9)
        ax.set_xlim(-0.1, 0.8)
        ax.set_ylim(-0.45, 0.45)
        ax.set_zlim(0, 0.9)
        ax.set_box_aspect((0.9, 0.9, 0.9))
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_zlabel("z [m]")
        ax.view_init(elev=15, azim=-70)
    fig.suptitle("Elipsoides de manipulabilidade — velocidade linear do TCP mantendo a orientação (‖q̇‖ ≤ 1 rad/s)",
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG / "elipsoides.png", dpi=110)
    plt.close(fig)
    print("  figura: figuras/elipsoides.png")


def main():
    import matplotlib
    if "--mostrar" not in sys.argv:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(exist_ok=True)
    tabela()
    arquivos = [FIG / f"{a}.png" for a in ("mapa_w_q4_q6", "elipsoides", "mapa_w_xz_cenario2")]
    if "--mostrar" in sys.argv and "--recalcular" not in sys.argv and all(a.exists() for a in arquivos):
        print("  (usando as figuras já geradas; --recalcular para refazer, ~1 min)")
    else:
        mapa_juntas(plt)
        elipsoides(plt)
        mapa_cartesiano(plt)
    if "--mostrar" in sys.argv:
        import matplotlib.image as mpimg
        for arq in ("mapa_w_q4_q6", "elipsoides", "mapa_w_xz_cenario2"):
            f = plt.figure(figsize=(12, 6))
            f.canvas.manager.set_window_title(arq)
            plt.imshow(mpimg.imread(FIG / f"{arq}.png"))
            plt.axis("off")
        plt.show()


if __name__ == "__main__":
    main()
