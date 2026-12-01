"""Acesso ao simulador MuJoCo: carga da cena, modo velocidade e medições.

Modo velocidade: o Menagerie define act1..act7 como servos de **posição**
(``general`` com bias afim). Aqui eles são reconfigurados em tempo de
execução como servos de **velocidade** — exatamente o que o elemento
``<velocity>`` do MJCF gera:

    τ = k_v (u − q̇),   u = q̇_ref  (ctrl em rad/s, limitado a ±180°/s)

mantendo o ``forcerange`` (torque máximo) original de cada junta. Uma
compensação de gravidade (``qfrc_bias``) é somada como feedforward, como faz
o controlador interno do robô real.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCENE_PATH = ROOT / "simulacao" / "inspection_cell.xml"

JOINTS = [f"joint{i}" for i in range(1, 8)]
ACTUATORS = [f"act{i}" for i in range(1, 8)]
# Ganho de velocidade por junta [N·m·s/rad] (juntas maiores, ganho maior).
KV = np.array([150.0, 150.0, 80.0, 80.0, 80.0, 40.0, 40.0])


class Sim:
    def __init__(self, modo: str = "velocidade", keyframe: str = "cell_home"):
        if not SCENE_PATH.exists():
            raise FileNotFoundError(f"Cena não encontrada: {SCENE_PATH} (rode ./setup_model.sh)")
        # Caminho absoluto: com caminho relativo, algumas versões do MuJoCo
        # resolvem errado o meshdir do arquivo incluído.
        self.model = mujoco.MjModel.from_xml_path(str(SCENE_PATH.resolve()))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.jids = [m.joint(n).id for n in JOINTS]
        self.aids = [m.actuator(n).id for n in ACTUATORS]
        self.qadr = np.array([m.jnt_qposadr[j] for j in self.jids])
        self.dadr = np.array([m.jnt_dofadr[j] for j in self.jids])
        self.tcp = m.site("link_tcp").id
        self.grip = m.actuator("gripper").id
        self.modo = modo
        if modo == "velocidade":
            from cinematica.robo import QD_MAX
            for k, a in enumerate(self.aids):
                m.actuator_gainprm[a, :] = 0.0
                m.actuator_biasprm[a, :] = 0.0
                m.actuator_gainprm[a, 0] = KV[k]
                m.actuator_biasprm[a, 2] = -KV[k]
                m.actuator_ctrlrange[a] = [-QD_MAX[k], QD_MAX[k]]
        mujoco.mj_resetDataKeyframe(m, self.data, m.key(keyframe).id)
        if modo == "velocidade":
            self.data.ctrl[self.aids] = 0.0
        mujoco.mj_forward(m, self.data)
        self._vel = np.zeros(6)

    # ---------------------------------------------------------- estado
    @property
    def t(self) -> float:
        return float(self.data.time)

    @property
    def dt(self) -> float:
        return float(self.model.opt.timestep)

    def set_q(self, q):
        """Teleporta o braço para q (só para preparar um cenário)."""
        self.data.qpos[self.qadr] = q
        self.data.qvel[self.dadr] = 0.0
        if self.modo != "velocidade":
            self.data.ctrl[self.aids] = q
        mujoco.mj_forward(self.model, self.data)

    def q(self) -> np.ndarray:
        return self.data.qpos[self.qadr].copy()

    def qd(self) -> np.ndarray:
        return self.data.qvel[self.dadr].copy()

    def tcp_pose(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = self.data.site_xmat[self.tcp].reshape(3, 3)
        T[:3, 3] = self.data.site_xpos[self.tcp]
        return T

    def tcp_vel(self) -> np.ndarray:
        """[v; ω] do TCP medido no simulador (referencial do mundo)."""
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE,
                                 self.tcp, self._vel, 0)
        return np.concatenate([self._vel[3:], self._vel[:3]])

    # ---------------------------------------------------------- passo
    def step(self, qd_cmd=None, q_cmd=None):
        d = self.data
        if self.modo == "velocidade" and qd_cmd is not None:
            d.ctrl[self.aids] = qd_cmd
        if self.modo != "velocidade" and q_cmd is not None:
            d.ctrl[self.aids] = q_cmd
        d.qfrc_applied[self.dadr] = d.qfrc_bias[self.dadr]
        mujoco.mj_step(self.model, d)


# -------------------------------------------------------------- viewer
def desenhar_elipsoide(viewer, centro, semi_eixos, U, escala=0.15, rgba=(0.2, 0.6, 1.0, 0.35)):
    """Desenha o elipsoide de manipulabilidade (velocidade linear) na cena do viewer."""
    scn = viewer.user_scn
    if scn.ngeom >= scn.maxgeom:
        return
    size = np.maximum(np.asarray(semi_eixos) * escala, 1e-4)
    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                        size, np.asarray(centro, float), np.asarray(U, float).flatten(),
                        np.asarray(rgba, np.float32))
    scn.ngeom += 1


def desenhar_ponto(viewer, pos, raio=0.008, rgba=(1, 0.2, 0.2, 0.8)):
    scn = viewer.user_scn
    if scn.ngeom >= scn.maxgeom:
        return
    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([raio, 0, 0]), np.asarray(pos, float), np.eye(3).flatten(),
                        np.asarray(rgba, np.float32))
    scn.ngeom += 1
