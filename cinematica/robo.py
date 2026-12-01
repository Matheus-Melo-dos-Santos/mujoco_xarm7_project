"""Parâmetros do UFACTORY xArm7 (com garra) — fonte única para toda a cinemática.

Convenção: **DH modificado (Craig)**. Transformação do elo i-1 para o elo i:

    T_i = Rx(alpha_{i-1}) · Tx(a_{i-1}) · Rz(theta_i + offset_i) · Tz(d_i)

Os valores foram derivados diretamente da cadeia de corpos do MJCF oficial
(vendor/mujoco_menagerie/ufactory_xarm7/xarm7.xml): cada corpo tem
``pos``/``quat`` em relação ao pai e a junta gira em torno de z local, o que
equivale exatamente a uma linha do DH modificado (ver README, Parte A). Batem
com a tabela DH modificada publicada pela UFACTORY para o xArm7.
"""

from __future__ import annotations

import numpy as np

N_JUNTAS = 7

# alpha_{i-1} [rad], a_{i-1} [m], d_i [m], offset_i [rad]
DH_MOD = np.array([
    #  alpha        a        d       offset
    [0.0,        0.0,     0.267,   0.0],   # junta 1
    [-np.pi / 2, 0.0,     0.0,     0.0],   # junta 2
    [np.pi / 2,  0.0,     0.293,   0.0],   # junta 3
    [np.pi / 2,  0.0525,  0.0,     0.0],   # junta 4
    [np.pi / 2,  0.0775,  0.3425,  0.0],   # junta 5
    [np.pi / 2,  0.0,     0.0,     0.0],   # junta 6
    [-np.pi / 2, 0.076,   0.097,   0.0],   # junta 7
])

# Base do robô: o primeiro elo (link_base) está 0.12 m acima da origem do mundo.
T_BASE = np.array([
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.12],
    [0.0, 0.0, 0.0, 1.0],
])

# Ferramenta: flange (elo 7) -> base da garra (Rz 180°) -> TCP 0.172 m à frente
# (site "link_tcp" do MJCF, ponta dos dedos).
T_TOOL = np.array([
    [-1.0, 0.0, 0.0, 0.0],
    [0.0, -1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.172],
    [0.0, 0.0, 0.0, 1.0],
])

# Limites de posição (folha de dados xArm7 = ranges do MJCF), rad.
# J1, J3, J5, J7: ±360°; J2: -118°..120°; J4: -11°..225°; J6: -97°..180°.
Q_MIN = np.array([-2 * np.pi, -2.059, -2 * np.pi, -0.19198, -2 * np.pi, -1.69297, -2 * np.pi])
Q_MAX = np.array([2 * np.pi, 2.0944, 2 * np.pi, 3.927, 2 * np.pi, 3.14159, 2 * np.pi])

# Velocidade máxima de junta (folha de dados xArm7: 180°/s em todas as juntas).
QD_MAX = np.full(N_JUNTAS, np.pi)

# Postura de repouso (keyframe "home" do Menagerie).
Q_HOME = np.array([0.0, -0.247, 0.0, 0.909, 0.0, 1.15644, 0.0])
