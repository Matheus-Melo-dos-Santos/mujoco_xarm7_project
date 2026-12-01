"""Jacobiana geométrica e manipulabilidade do xArm7.

Referencial: **mundo**. Ponto de referência: **TCP**. Dimensão: 6×7,
com as linhas ordenadas como [v_x, v_y, v_z, ω_x, ω_y, ω_z]:

    J_i = [ z_i × (p_TCP − o_i) ;  z_i ]

em que z_i e o_i são o eixo e a origem da junta i (eixo z do elo i no DH
modificado).
"""

from __future__ import annotations

import numpy as np

from .fkine import fkine, frames


def jacobiana(q) -> np.ndarray:
    Ts = frames(q)
    p = Ts[-1][:3, 3]
    J = np.zeros((6, 7))
    for i in range(7):
        Ti = Ts[i + 1]  # elo i+1: a junta i+1 gira em torno do seu z
        z, o = Ti[:3, 2], Ti[:3, 3]
        J[:3, i] = np.cross(z, p - o)
        J[3:, i] = z
    return J


def jacobiana_numerica(q, h: float = 1e-6) -> np.ndarray:
    """Jacobiana por diferenças finitas centrais da fkine (para validação)."""
    from .fkine import rot_log

    q = np.asarray(q, dtype=float)
    J = np.zeros((6, 7))
    for i in range(7):
        dq = np.zeros(7)
        dq[i] = h
        Tp, Tm = fkine(q + dq), fkine(q - dq)
        J[:3, i] = (Tp[:3, 3] - Tm[:3, 3]) / (2 * h)
        J[3:, i] = rot_log(Tp[:3, :3] @ Tm[:3, :3].T) / (2 * h)
    return J


def manipulabilidade(J: np.ndarray) -> dict:
    """w = sqrt(det(J Jᵀ)), κ = σmax/σmin e σmin."""
    s = np.linalg.svd(J, compute_uv=False)
    w = float(np.prod(s))  # = sqrt(det(J Jᵀ)) para J com mais colunas que linhas
    smin = float(s[-1])
    kappa = float(s[0] / smin) if smin > 1e-12 else np.inf
    return {"w": w, "kappa": kappa, "sigma_min": smin, "sigma": s}


def elipsoide_velocidade(J: np.ndarray, orientacao_fixa: bool = True):
    """Semi-eixos e direções do elipsoide de velocidade linear (‖q̇‖ ≤ 1).

    ``orientacao_fixa=True`` (padrão): velocidades lineares possíveis **sem girar
    a ferramenta** — J_v restrita ao núcleo de J_ω. É o que importa nas tarefas
    com a garra para baixo e é o que degenera na singularidade do cotovelo
    (o elipsoide só de J_v não achata ali: o punho com offset ainda move o TCP
    radialmente, mas girando a ferramenta).
    """
    if orientacao_fixa:
        _, sw, Vt = np.linalg.svd(J[3:, :])
        N = Vt[np.sum(sw > 1e-9):].T        # base ortonormal do núcleo de J_ω
        U, s, _ = np.linalg.svd(J[:3, :] @ N)
    else:
        U, s, _ = np.linalg.svd(J[:3, :])
    return s, U
