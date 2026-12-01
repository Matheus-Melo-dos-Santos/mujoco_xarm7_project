"""Cinemática direta T(q) do xArm7 por DH modificado (sem usar o MuJoCo)."""

from __future__ import annotations

import numpy as np

from .robo import DH_MOD, T_BASE, T_TOOL


def rotx(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rotz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def dh_mod(alpha: float, a: float, d: float, theta: float) -> np.ndarray:
    """Rx(alpha) · Tx(a) · Rz(theta) · Tz(d)  (Craig)."""
    ca, sa = np.cos(alpha), np.sin(alpha)
    ct, st = np.cos(theta), np.sin(theta)
    return np.array([
        [ct, -st, 0.0, a],
        [st * ca, ct * ca, -sa, -d * sa],
        [st * sa, ct * sa, ca, d * ca],
        [0.0, 0.0, 0.0, 1.0],
    ])


def frames(q) -> list[np.ndarray]:
    """Transformações no mundo: [base, elo1, ..., elo7, TCP]."""
    q = np.asarray(q, dtype=float)
    T = T_BASE.copy()
    out = [T.copy()]
    for (alpha, a, d, off), qi in zip(DH_MOD, q):
        T = T @ dh_mod(alpha, a, d, qi + off)
        out.append(T.copy())
    out.append(T @ T_TOOL)
    return out


def fkine(q) -> np.ndarray:
    """Pose homogênea 4×4 do TCP (ponta da garra) no referencial do mundo."""
    return frames(q)[-1]


def rot_error_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    """Ângulo (graus) da rotação relativa R_aᵀ R_b."""
    c = (np.trace(R_a.T @ R_b) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def rot_log(R: np.ndarray) -> np.ndarray:
    """Vetor de rotação (eixo·ângulo) de R."""
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    th = np.arccos(c)
    if th < 1e-9:
        return np.zeros(3)
    if np.pi - th < 1e-6:
        # perto de 180°: eixo pelo maior elemento diagonal de (R + I)/2
        M = (R + np.eye(3)) / 2.0
        k = int(np.argmax(np.diag(M)))
        axis = M[:, k] / np.sqrt(M[k, k])
        return th * axis
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return th / (2.0 * np.sin(th)) * w


def pose_error(T_d: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Erro 6D [e_p; e_o] no mundo, de T para T_d (e_o = log(R_d Rᵀ))."""
    e_p = T_d[:3, 3] - T[:3, 3]
    e_o = rot_log(T_d[:3, :3] @ T[:3, :3].T)
    return np.concatenate([e_p, e_o])
