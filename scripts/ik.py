"""Adaptador da aplicação (Projeto 1) para a cinemática do pacote ``cinematica``.

Antes este arquivo tinha um solver próprio baseado em ``mj_jacSite`` do MuJoCo.
No Projeto 2 a cinemática passou a ser implementada à mão (DH modificado +
jacobiana geométrica) em ``cinematica/``; aqui só se mantém a interface usada
por ``cell.py`` (``forward``, ``solve``) para haver uma única implementação.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cinematica.fkine import fkine  # noqa: E402
from cinematica.ikine import Q_MAX_IK, Q_MIN_IK, ikine  # noqa: E402

# Orientação padrão da ferramenta: eixo z do TCP para baixo e eixo de
# fechamento da garra (y do TCP) alinhado ao y do mundo.
R_TOOL_DOWN = np.array([
    [-1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, -1.0],
])

# Na aplicação, as juntas contínuas ficam em ±π para evitar voltas completas.
Q_MIN_APP = np.maximum(Q_MIN_IK, -np.pi)
Q_MAX_APP = np.minimum(Q_MAX_IK, np.pi)


def tool_down(yaw: float = 0.0) -> np.ndarray:
    """Orientação 'ferramenta para baixo' girada de ``yaw`` rad em torno de z do mundo."""
    c, s = np.cos(yaw), np.sin(yaw)
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return rz @ R_TOOL_DOWN


@dataclass
class IKResult:
    q: np.ndarray
    success: bool
    pos_error: float  # m
    rot_error: float  # rad
    iterations: int


class ArmIK:
    def __init__(self, model=None, joint_names=None, site_name: str = "link_tcp", q_rest=None):
        self.q_rest = np.zeros(7) if q_rest is None else np.asarray(q_rest, float)

    def forward(self, q):
        T = fkine(q)
        return T[:3, 3].copy(), T[:3, :3].copy()

    def solve(self, target_pos, target_rot=R_TOOL_DOWN, q_init=None) -> IKResult:
        T = np.eye(4)
        T[:3, 3] = target_pos
        T[:3, :3] = R_TOOL_DOWN if target_rot is None else target_rot
        r = ikine(T, q0=q_init, pos_only=target_rot is None, q_rest=self.q_rest,
                  tol_p=1e-4, tol_o=2e-3, q_min=Q_MIN_APP, q_max=Q_MAX_APP, restarts=6)
        return IKResult(r.q, r.ok, r.erro_pos, r.erro_ori, r.iteracoes)
