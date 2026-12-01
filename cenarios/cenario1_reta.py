"""Cenário 1 — movimento cartesiano em reta com perfil trapezoidal de velocidade.

Aplicação (Projeto 1): o TCP passa em linha reta, a 12 cm das peças, de cima
da bandeja A (y=+0.22) para cima da bandeja B (y=−0.22), com a garra apontando
para baixo — o trecho de transporte da célula de organização.
Longe de singularidades (σ_min ≈ 0.15–0.19).

    python cenarios/cenario1_reta.py            # gera figura + CSV
    python cenarios/cenario1_reta.py --ao-vivo  # viewer + gráficos ao vivo (vídeo)
"""

from __future__ import annotations

import numpy as np

from base import ControleCfg, args_padrao, executar, mostrar, perfil_trapezoidal, salvar_figura

from cinematica.ikine import ikine_or_raise
from cinematica.robo import Q_HOME

R_BAIXO = np.array([[-1.0, 0, 0], [0, 1.0, 0], [0, 0, -1.0]])
P0 = np.array([0.42, 0.22, 0.30])
P1 = np.array([0.42, -0.22, 0.30])
VMAX, AMAX = 0.10, 0.20     # m/s, m/s²
ESPERA = 0.5                # s parado antes e depois


def pose(p):
    T = np.eye(4)
    T[:3, :3] = R_BAIXO
    T[:3, 3] = p
    return T


L = float(np.linalg.norm(P1 - P0))
U = (P1 - P0) / L
T_MOV = perfil_trapezoidal(0, L, VMAX, AMAX)[2]
DURACAO = T_MOV + 2 * ESPERA


def trajetoria(t):
    s, sd, _ = perfil_trapezoidal(t - ESPERA, L, VMAX, AMAX)
    xd = np.zeros(6)
    xd[:3] = sd * U
    return pose(P0 + s * U), xd


def main():
    a = args_padrao(__doc__)
    q0 = ikine_or_raise(pose(P0), q0=Q_HOME)
    cfg = ControleCfg(metodo="dls", K=10.0)
    reg = executar("Cenário 1 — reta A→B", trajetoria, DURACAO, q0, cfg,
                   viewer=a.viewer, ao_vivo=a.ao_vivo)
    print(reg.resumo())
    salvar_figura(reg, f"Cenário 1 — reta {P0.tolist()} → {P1.tolist()} m\nperfil trapezoidal "
                       f"v_max={VMAX} m/s, a_max={AMAX} m/s², DLS, K=10 s⁻¹", "cenario1_reta",
                  marcas=[(ESPERA, "início"), (ESPERA + VMAX / AMAX, "fim aceleração"),
                          (ESPERA + T_MOV - VMAX / AMAX, "início frenagem"), (ESPERA + T_MOV, "fim")])
    if a.mostrar:
        mostrar(["cenario1_reta"])


if __name__ == "__main__":
    main()
