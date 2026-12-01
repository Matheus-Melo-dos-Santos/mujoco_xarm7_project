"""Controle de velocidade resolved-rate em malha fechada.

    q̇ = J†(q) (ẋ_d + K (x_d − x))  +  (I − J†J) q̇₀

- J† = pseudo-inversa pura (``"pinv"``) ou mínimos quadrados amortecidos
  (``"dls"``) com λ variável em função de σ_min (Nakamura/Maciejewski):

      λ² = 0                         se σ_min ≥ ε
      λ² = (1 − (σ_min/ε)²) λ_max²   se σ_min < ε

  Longe da singularidade DLS = pinv (sem erro extra); perto dela, λ cresce
  suavemente e limita ‖q̇‖ ≈ ‖u‖ / (2λ) em troca de erro de rastreamento.
- q̇₀ (opcional): tarefa secundária no espaço nulo (ex.: ∇w para maximizar
  a manipulabilidade).
- Limites: (1) **posição** — componente que empurra uma junta para além de
  uma margem do limite é zerada; (2) **velocidade** — se algum |q̇_i| passar
  de q̇_max, o vetor inteiro é **escalonado** pelo mesmo fator (preserva a
  direção da ferramenta, só fica mais lento).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fkine import fkine, pose_error
from .jacobiana import jacobiana, manipulabilidade
from .robo import Q_MAX, Q_MIN, QD_MAX


@dataclass
class ControleCfg:
    metodo: str = "dls"           # "pinv" | "dls"
    K: float = 5.0                # ganho proporcional [1/s]
    eps: float = 0.04             # limiar de σ_min para ativar o amortecimento
    lam_max: float = 0.05         # λ máximo
    margem_lim: float = 0.05      # rad: margem antes do limite de posição
    pos_only: bool = False        # True: controla só a posição (3D)


@dataclass
class SaidaControle:
    qd: np.ndarray
    qd_bruto: np.ndarray          # antes da saturação/escalonamento
    erro: np.ndarray              # erro 6D (ou 3D)
    w: float
    sigma_min: float
    lam: float
    escala: float                 # fator de escalonamento (1 = sem saturação)
    no_limite: np.ndarray         # juntas bloqueadas pelo limite de posição


def resolved_rate(q, T_d, xd_d, cfg: ControleCfg, qd0=None) -> SaidaControle:
    q = np.asarray(q, float)
    J = jacobiana(q)
    m = manipulabilidade(J)
    e = pose_error(T_d, fkine(q))
    xd_d = np.asarray(xd_d, float)
    if cfg.pos_only:
        J, e, xd_d = J[:3], e[:3], xd_d[:3]
    u = xd_d + cfg.K * e

    s = np.linalg.svd(J, compute_uv=False)
    smin = float(s[-1])
    if cfg.metodo == "pinv":
        lam = 0.0
        J_inv = np.linalg.pinv(J, rcond=1e-12)
    else:
        lam2 = 0.0 if smin >= cfg.eps else (1.0 - (smin / cfg.eps) ** 2) * cfg.lam_max ** 2
        lam = float(np.sqrt(lam2))
        J_inv = J.T @ np.linalg.inv(J @ J.T + lam2 * np.eye(J.shape[0]))
    qd = J_inv @ u
    if qd0 is not None:
        qd = qd + (np.eye(7) - J_inv @ J) @ np.asarray(qd0, float)
    qd_bruto = qd.copy()

    # Limite de posição: não deixa avançar além de (limite − margem).
    alto = (q > Q_MAX - cfg.margem_lim) & (qd > 0)
    baixo = (q < Q_MIN + cfg.margem_lim) & (qd < 0)
    no_limite = alto | baixo
    qd[no_limite] = 0.0

    # Limite de velocidade: escalonamento uniforme.
    razao = np.max(np.abs(qd) / QD_MAX)
    escala = 1.0 / razao if razao > 1.0 else 1.0
    qd *= escala
    return SaidaControle(qd, qd_bruto, e, m["w"], m["sigma_min"], lam, escala, no_limite)


def gradiente_w(q, h: float = 1e-4) -> np.ndarray:
    """∇_q w por diferenças finitas (para a tarefa de espaço nulo)."""
    q = np.asarray(q, float)
    g = np.zeros(7)
    for i in range(7):
        dq = np.zeros(7)
        dq[i] = h
        g[i] = (manipulabilidade(jacobiana(q + dq))["w"]
                - manipulabilidade(jacobiana(q - dq))["w"]) / (2 * h)
    return g
