"""Cinemática inversa numérica do xArm7: ikine(T_d) -> q.

Método: **DLS iterativo** (Levenberg–Marquardt) pela jacobiana geométrica
própria (``jacobiana.py``), sem usar o MuJoCo:

    Δq = Jᵀ (J Jᵀ + λ² I)⁻¹ W e  +  (I − J⁺J) k₀ (q_rest − q)

- ``e`` = erro 6D [posição; log(R_d Rᵀ)] no mundo (ou só posição, 3D).
- O xArm7 é redundante (7 juntas, 6 restrições): existe uma **família contínua**
  de soluções (auto-movimento do "cotovelo") além de ramos discretos. O termo
  de espaço nulo escolhe, dentro da família, a mais próxima de ``q_rest``.
- **Limites de junta**: cada iteração é projetada na faixa [q_min, q_max].
- **Pose inalcançável / limite**: se não convergir, ``ok=False`` e ``motivo``
  explica; ``ikine_or_raise`` levanta ``IKError`` em vez de devolver lixo.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .fkine import fkine, pose_error
from .jacobiana import jacobiana
from .robo import Q_HOME, Q_MAX, Q_MIN

# Juntas contínuas (±360°): J1, J3, J5, J7. A IK resolve com os limites reais e,
# no fim, escolhe o equivalente (±2π) mais próximo da referência.
CONTINUAS = np.array([0, 2, 4, 6])
Q_MIN_IK, Q_MAX_IK = Q_MIN, Q_MAX
ALCANCE_MAX = 0.649 + np.hypot(0.076, 0.097 + 0.172)  # ombro→punho esticado + punho→TCP


def wrap_near(q, ref) -> np.ndarray:
    """Leva as juntas contínuas para o equivalente (±2π) mais próximo de ``ref``."""
    q = np.asarray(q, float).copy()
    ref = np.asarray(ref, float)
    d = q[CONTINUAS] - ref[CONTINUAS]
    q[CONTINUAS] = ref[CONTINUAS] + (d + np.pi) % (2 * np.pi) - np.pi
    return np.clip(q, Q_MIN, Q_MAX)


class IKError(RuntimeError):
    pass


@dataclass
class IKResult:
    q: np.ndarray
    ok: bool
    erro_pos: float      # m
    erro_ori: float      # rad
    iteracoes: int
    motivo: str = ""
    tentativas: int = 1
    extras: dict = field(default_factory=dict)


def _solve_once(T_d, q0, pos_only, max_iter, tol_p, tol_o, lam, w_ori,
                null_gain, max_step, q_rest, q_min, q_max) -> IKResult:
    q = np.clip(np.asarray(q0, float).copy(), q_min, q_max)
    ep = eo = np.inf
    for it in range(1, max_iter + 1):
        e = pose_error(T_d, fkine(q))
        ep, eo = float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))
        if ep < tol_p and (pos_only or eo < tol_o):
            return IKResult(q, True, ep, eo, it)
        J = jacobiana(q)
        if pos_only:
            J, e = J[:3], e[:3]
        else:
            J = np.vstack([J[:3], w_ori * J[3:]])
            e = np.concatenate([e[:3], w_ori * e[3:]])
        A = J @ J.T + lam ** 2 * np.eye(J.shape[0])
        J_dls = J.T @ np.linalg.inv(A)
        dq = J_dls @ e
        # Tarefa secundária só longe da convergência: com DLS o projetor
        # (I − J⁺J) não é exato e, perto do alvo, o termo de postura "briga"
        # com o erro e trava a convergência em ~1e-5 m.
        if ep > 1e-3 or (not pos_only and eo > 1e-2):
            dq += (np.eye(7) - J_dls @ J) @ (null_gain * (q_rest - q))
        n = np.linalg.norm(dq)
        if n > max_step:
            dq *= max_step / n
        q = np.clip(q + dq, q_min, q_max)
    return IKResult(q, False, ep, eo, max_iter)


def ikine(
    T_d: np.ndarray,
    q0=None,
    pos_only: bool = False,
    max_iter: int = 300,
    tol_p: float = 1e-5,
    tol_o: float = 1e-4,
    lam: float = 0.005,
    w_ori: float = 0.4,
    null_gain: float = 0.02,
    max_step: float = 0.2,
    q_rest=Q_HOME,
    q_min=Q_MIN_IK,
    q_max=Q_MAX_IK,
    restarts: int = 8,
    seed: int = 0,
) -> IKResult:
    """Resolve a IK. Tenta a partir de ``q0`` (continuidade), da postura de
    repouso e de sementes aleatórias; devolve a primeira que converge ou,
    se nenhuma, a de menor erro com ``ok=False`` e o ``motivo``."""
    T_d = np.asarray(T_d, float)
    q_rest = np.asarray(q_rest, float)
    seeds = ([np.asarray(q0, float)] if q0 is not None else []) + [q_rest]
    rng = np.random.default_rng(seed)
    seeds += [rng.uniform(q_min, q_max) for _ in range(restarts)]
    best = None
    for k, s in enumerate(seeds, start=1):
        r = _solve_once(T_d, s, pos_only, max_iter, tol_p, tol_o, lam, w_ori,
                        null_gain, max_step, q_rest, q_min, q_max)
        r.tentativas = k
        r.q = wrap_near(r.q, seeds[0])
        if r.ok:
            return r
        if best is None or r.erro_pos + 0.1 * r.erro_ori < best.erro_pos + 0.1 * best.erro_ori:
            best = r
    # Diagnóstico de falha
    no_limite = np.isclose(best.q, q_min, atol=1e-3) | np.isclose(best.q, q_max, atol=1e-3)
    alcance = np.linalg.norm(T_d[:3, 3] - np.array([0, 0, 0.387]))
    if alcance > ALCANCE_MAX:
        best.motivo = (f"pose inalcançável: TCP a {alcance:.3f} m do ombro "
                       f"(alcance máximo {ALCANCE_MAX:.3f} m)")
    elif no_limite.any():
        juntas = ", ".join(f"q{i + 1}" for i in np.flatnonzero(no_limite))
        best.motivo = f"não convergiu com juntas no limite ({juntas})"
    else:
        best.motivo = "não convergiu (pose fora do espaço de trabalho com essa orientação)"
    return best


def ikine_or_raise(T_d, **kw) -> np.ndarray:
    r = ikine(T_d, **kw)
    if not r.ok:
        raise IKError(f"{r.motivo} | erro {r.erro_pos * 1000:.2f} mm, {np.degrees(r.erro_ori):.2f}°")
    return r.q


def ikine_solucoes(T_d, n_sementes: int = 40, dist_min: float = 0.5, seed: int = 1,
                   q_ref=Q_HOME, **kw) -> list[IKResult]:
    """Busca várias soluções distintas para a mesma pose.

    Sem o termo de espaço nulo (``null_gain=0``) cada semente converge para
    um ponto diferente da família de soluções. Soluções a menos de
    ``dist_min`` rad (norma) de outra já encontrada são descartadas.
    Ordena pela distância a ``q_ref`` — é a regra usada para escolher.
    """
    rng = np.random.default_rng(seed)
    sols: list[IKResult] = []
    for _ in range(n_sementes):
        s = rng.uniform(Q_MIN_IK, Q_MAX_IK)
        r = _solve_once(np.asarray(T_d, float), s, False, 400, 1e-5, 1e-4, 0.005, 0.4,
                        0.0, 0.2, np.asarray(q_ref, float), Q_MIN_IK, Q_MAX_IK)
        if not r.ok:
            continue
        r.q = wrap_near(r.q, q_ref)
        if all(np.linalg.norm(wrap_near(r.q, o.q) - o.q) > dist_min for o in sols):
            sols.append(r)
    sols.sort(key=lambda r: np.linalg.norm(r.q - q_ref))
    return sols
