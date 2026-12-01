"""Controlador da célula de organização: movimentos, garra, slots e tarefas.

Cada tarefa é um *gerador* Python: a cada ``next()`` ela atualiza as
referências dos atuadores e o laço principal executa **um** passo de física
(``mj_step``). Assim a simulação, o viewer e o terminal continuam responsivos
durante os movimentos, e uma tarefa pode ser cancelada a qualquer momento.

O agarramento é puramente físico: a peça é um corpo livre e fica presa entre
os dedos apenas por contato e atrito (sem "solda" ou restrição artificial).
"""

from __future__ import annotations

from typing import Iterator

import mujoco
import numpy as np

from ik import ArmIK, IKResult, tool_down

JOINT_NAMES = [f"joint{i}" for i in range(1, 8)]
ACTUATOR_NAMES = [f"act{i}" for i in range(1, 8)]
PAD_GEOMS = {
    "left": ["left_finger_pad_1", "left_finger_pad_2"],
    "right": ["right_finger_pad_1", "right_finger_pad_2"],
}

GRIPPER_OPEN = 0.0
GRIPPER_CLOSED = 255.0

# Geometria da tarefa (m).
APPROACH_HEIGHT = 0.12      # altura de aproximação acima do topo da peça/slot
GRASP_TCP_ABOVE_BASE = 0.008  # TCP (ponta dos dedos) fica 8 mm acima da base da peça
PLACE_CLEARANCE = 0.004     # folga ao soltar a peça sobre o slot
MIN_TCP_Z = 0.185           # não deixa o TCP descer abaixo do tampo das bandejas
SLOT_RADIUS = 0.045         # peça a menos disso do centro "ocupa" o slot

Task = Iterator[None]


class TaskError(RuntimeError):
    pass


class SortingCell:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, log=print):
        self.model = model
        self.data = data
        self.log = log
        self.dt = model.opt.timestep

        def oid(kind, name):
            idx = mujoco.mj_name2id(model, kind, name)
            if idx < 0:
                raise RuntimeError(f"Elemento '{name}' não encontrado no modelo.")
            return idx

        self.joint_ids = [oid(mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINT_NAMES]
        self.actuator_ids = [oid(mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ACTUATOR_NAMES]
        self.gripper_id = oid(mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper")
        self.qadr = np.array([model.jnt_qposadr[j] for j in self.joint_ids])
        self.dadr = np.array([model.jnt_dofadr[j] for j in self.joint_ids])
        self.tcp_id = oid(mujoco.mjtObj.mjOBJ_SITE, "link_tcp")
        self.target_mocap = model.body_mocapid[oid(mujoco.mjtObj.mjOBJ_BODY, "target")]
        self.key_id = oid(mujoco.mjtObj.mjOBJ_KEY, "cell_home")

        for name, jid, aid in zip(JOINT_NAMES, self.joint_ids, self.actuator_ids):
            if model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_HINGE:
                raise RuntimeError(f"{name} não é uma junta rotacional (hinge).")
            if not model.jnt_limited[jid]:
                raise RuntimeError(f"{name} não possui limites articulares definidos.")
            if model.actuator_trntype[aid] != mujoco.mjtTrn.mjTRN_JOINT:
                raise RuntimeError(f"{model.actuator(aid).name} não atua diretamente sobre uma junta.")

        # Slots: sites "slot_XX" definidos na cena.
        self.slots: dict[str, int] = {}
        for i in range(model.nsite):
            name = model.site(i).name
            if name.startswith("slot_"):
                self.slots[name[5:]] = i
        # Peças: corpos com junta livre chamados "part_N".
        self.parts: dict[str, int] = {}
        for i in range(model.nbody):
            name = model.body(i).name
            if name.startswith("part_") and model.body_jntnum[i] == 1:
                self.parts[name] = i
        self.part_geoms = {
            name: {g for g in range(model.ngeom) if model.geom_bodyid[g] == bid}
            for name, bid in self.parts.items()
        }
        self.pad_geoms = {
            side: {oid(mujoco.mjtObj.mjOBJ_GEOM, g) for g in names}
            for side, names in PAD_GEOMS.items()
        }

        self.reset()
        self.q_home = self.q_cmd.copy()
        self.ik = ArmIK(model, JOINT_NAMES, "link_tcp", q_rest=self.q_home)

    # ================================================================ estado
    def reset(self):
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.key_id)
        mujoco.mj_forward(self.model, self.data)
        self.q_cmd = self.data.ctrl[self.actuator_ids].copy()
        self.grip_cmd = float(self.data.ctrl[self.gripper_id])

    def step(self):
        """Aplica as referências e avança um passo de física."""
        d = self.data
        d.ctrl[self.actuator_ids] = self.q_cmd
        d.ctrl[self.gripper_id] = self.grip_cmd
        # Compensação de gravidade/Coriolis do braço (feedforward), como no
        # controlador real: reduz o erro de regime dos atuadores de posição.
        d.qfrc_applied[self.dadr] = d.qfrc_bias[self.dadr]
        mujoco.mj_step(self.model, d)

    @property
    def q(self) -> np.ndarray:
        return self.data.qpos[self.qadr].copy()

    def tcp_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return (self.data.site_xpos[self.tcp_id].copy(),
                self.data.site_xmat[self.tcp_id].reshape(3, 3).copy())

    def slot_pos(self, slot: str) -> np.ndarray:
        slot = slot.upper()
        if slot not in self.slots:
            raise TaskError(f"Slot '{slot}' não existe. Slots: {', '.join(sorted(self.slots))}")
        return self.data.site_xpos[self.slots[slot]].copy()

    def part_pos(self, part: str) -> np.ndarray:
        return self.data.xpos[self.parts[part]].copy()

    def part_half_height(self, part: str) -> float:
        g = next(iter(self.part_geoms[part]))
        gtype = self.model.geom_type[g]
        size = self.model.geom_size[g]
        if gtype in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER):
            return float(size[2] if gtype == mujoco.mjtGeom.mjGEOM_BOX else size[1])
        return float(size[0])

    def occupancy(self) -> dict[str, str | None]:
        """Qual peça está em cada slot (medido pela posição real das peças)."""
        occ: dict[str, str | None] = {s: None for s in self.slots}
        for part in self.parts:
            p = self.part_pos(part)
            for s in self.slots:
                c = self.slot_pos(s)
                if np.linalg.norm(p[:2] - c[:2]) < SLOT_RADIUS and abs(p[2] - c[2]) < 0.08:
                    occ[s] = part
        return occ

    def held_part(self) -> str | None:
        """Peça em contato com os dois dedos ao mesmo tempo (agarrada)."""
        touching: dict[str, set[str]] = {}
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            for g_pad, g_other in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                for side, pads in self.pad_geoms.items():
                    if g_pad in pads:
                        for part, geoms in self.part_geoms.items():
                            if g_other in geoms:
                                touching.setdefault(part, set()).add(side)
        for part, sides in touching.items():
            if sides == {"left", "right"}:
                return part
        return None

    def set_target_marker(self, pos):
        self.data.mocap_pos[self.target_mocap] = np.asarray(pos, float)

    def target_marker(self) -> np.ndarray:
        return self.data.mocap_pos[self.target_mocap].copy()

    # ============================================================ primitivas
    def wait(self, seconds: float) -> Task:
        for _ in range(max(1, int(seconds / self.dt))):
            yield

    def move_joints(self, q_target, duration: float | None = None, max_speed: float = 1.0) -> Task:
        """Interpolação suave (smoothstep) das 7 referências articulares."""
        q_target = np.asarray(q_target, float)
        lo = self.model.actuator_ctrlrange[self.actuator_ids, 0]
        hi = self.model.actuator_ctrlrange[self.actuator_ids, 1]
        if np.any(q_target < lo) or np.any(q_target > hi):
            raise TaskError("Referência articular fora dos limites dos atuadores.")
        start = self.q_cmd.copy()
        if duration is None:
            # 1.5x porque o pico de velocidade do smoothstep é 1.5x a média.
            duration = max(0.6, 1.5 * float(np.max(np.abs(q_target - start))) / max_speed)
        steps = max(1, int(duration / self.dt))
        for k in range(1, steps + 1):
            u = k / steps
            blend = u * u * (3.0 - 2.0 * u)
            self.q_cmd = start + blend * (q_target - start)
            yield
        # Pequena espera para os atuadores assentarem.
        yield from self.wait(0.15)

    def solve(self, pos, rot=None, q_init=None) -> IKResult:
        rot = tool_down() if rot is None else rot
        res = self.ik.solve(pos, rot, q_init=self.q_cmd if q_init is None else q_init)
        if not res.success and res.pos_error > 2e-3:
            raise TaskError(
                f"Posição ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}) inalcançável "
                f"com a ferramenta para baixo (erro {res.pos_error * 1000:.1f} mm)."
            )
        return res

    def move_to(self, pos, rot=None, max_speed: float = 1.0) -> Task:
        """Vai até ``pos`` (TCP) por interpolação no espaço das juntas."""
        res = self.solve(np.asarray(pos, float), rot)
        yield from self.move_joints(res.q, max_speed=max_speed)

    def move_linear(self, pos, rot=None, speed: float = 0.08) -> Task:
        """Trajetória cartesiana em linha reta do TCP até ``pos``.

        A reta é discretizada a cada ~5 mm e cada ponto é resolvido por IK a
        partir da solução anterior (continuidade das juntas).
        """
        start = self._tcp_cmd_pos()
        end = np.asarray(pos, float)
        dist = float(np.linalg.norm(end - start))
        n = max(2, int(dist / 0.005))
        waypoints = []
        q = self.q_cmd.copy()
        for i in range(1, n + 1):
            res = self.solve(start + (end - start) * i / n, rot, q_init=q)
            q = res.q
            waypoints.append(q)
        duration = max(0.3, dist / speed)
        steps = max(1, int(duration / self.dt))
        path = np.vstack([self.q_cmd] + waypoints)
        for k in range(1, steps + 1):
            u = k / steps
            s = (u * u * (3.0 - 2.0 * u)) * (len(path) - 1)
            i = min(int(s), len(path) - 2)
            self.q_cmd = path[i] + (s - i) * (path[i + 1] - path[i])
            yield
        yield from self.wait(0.15)

    def _tcp_cmd_pos(self) -> np.ndarray:
        return self.ik.forward(self.q_cmd)[0]

    def gripper(self, value: float, duration: float = 0.6) -> Task:
        start = self.grip_cmd
        steps = max(1, int(duration / self.dt))
        for k in range(1, steps + 1):
            self.grip_cmd = start + (value - start) * k / steps
            yield
        yield from self.wait(0.3)

    # =============================================================== tarefas
    def go_home(self) -> Task:
        self.log("→ repouso")
        yield from self.move_joints(self.q_home)

    def go_to_point(self, pos) -> Task:
        pos = np.asarray(pos, float)
        if pos[2] < MIN_TCP_Z:
            raise TaskError(f"z={pos[2]:.3f} m está abaixo do mínimo seguro ({MIN_TCP_Z} m).")
        res = self.solve(pos)
        self.set_target_marker(pos)
        self.log(f"→ ponto ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}) m | IK: "
                 f"erro {res.pos_error * 1000:.2f} mm, {res.iterations} iterações")
        self.log("   q = [" + ", ".join(f"{v:+.3f}" for v in res.q) + "] rad")
        yield from self.move_joints(res.q)
        yield from self.wait(0.3)
        reached, _ = self.tcp_pose()
        self.log(f"   TCP medido ({reached[0]:.3f}, {reached[1]:.3f}, {reached[2]:.3f}) m, "
                 f"desvio {np.linalg.norm(reached - pos) * 1000:.1f} mm")

    def pick(self, slot: str) -> Task:
        slot = slot.upper()
        self.slot_pos(slot)  # valida o nome
        part = self.occupancy().get(slot)
        if part is None:
            raise TaskError(f"Slot {slot} está vazio.")
        if self.held_part():
            raise TaskError("A garra já está segurando uma peça.")
        p = self.part_pos(part)
        base_z = p[2] - self.part_half_height(part)
        grasp = np.array([p[0], p[1], max(base_z + GRASP_TCP_ABOVE_BASE, MIN_TCP_Z)])
        above = grasp + [0, 0, APPROACH_HEIGHT]
        self.log(f"  pegar {part} em {slot}")
        yield from self.gripper(GRIPPER_OPEN, 0.3)
        yield from self.move_to(above)
        yield from self.move_linear(grasp)
        yield from self.gripper(GRIPPER_CLOSED, 0.8)
        yield from self.move_linear(above)
        held = self.held_part()
        if held != part:
            raise TaskError(f"Falha ao agarrar {part} (garra sem contato nos dois dedos).")
        self.log(f"  {part} agarrada")

    def place(self, slot: str) -> Task:
        slot = slot.upper()
        self.slot_pos(slot)  # valida o nome
        part = self.held_part()
        if part is None:
            raise TaskError("Nenhuma peça na garra.")
        if self.occupancy().get(slot):
            raise TaskError(f"Slot {slot} já está ocupado.")
        c = self.slot_pos(slot)
        # Mantém o mesmo deslocamento vertical peça↔TCP com que foi agarrada.
        tcp, _ = self.tcp_pose()
        offset = self.part_pos(part)[2] - tcp[2]
        drop_z = c[2] + self.part_half_height(part) + PLACE_CLEARANCE - offset
        target = np.array([c[0], c[1], max(drop_z, MIN_TCP_Z)])
        above = target + [0, 0, APPROACH_HEIGHT]
        self.log(f"  soltar {part} em {slot}")
        yield from self.move_to(above)
        yield from self.move_linear(target, speed=0.06)
        yield from self.gripper(GRIPPER_OPEN, 0.5)
        yield from self.move_linear(above)
        if self.occupancy().get(slot) != part:
            raise TaskError(f"{part} não ficou assentada em {slot}.")

    def transfer(self, src: str, dst: str) -> Task:
        src, dst = src.upper(), dst.upper()
        self.slot_pos(src), self.slot_pos(dst)  # valida nomes
        if src == dst:
            raise TaskError("Origem e destino são o mesmo slot.")
        occ = self.occupancy()
        if occ[src] is None:
            raise TaskError(f"Slot {src} está vazio.")
        if occ[dst] is not None:
            raise TaskError(f"Slot {dst} está ocupado por {occ[dst]}. Use 'swap'.")
        self.log(f"→ mover {src} → {dst}")
        yield from self.pick(src)
        yield from self.place(dst)

    def swap(self, a: str, b: str) -> Task:
        """Troca o conteúdo de dois slots usando um slot livre como buffer."""
        a, b = a.upper(), b.upper()
        occ = self.occupancy()
        if occ.get(a) is None and occ.get(b) is None:
            raise TaskError("Os dois slots estão vazios.")
        if occ.get(a) is None or occ.get(b) is None:
            src, dst = (b, a) if occ.get(a) is None else (a, b)
            yield from self.transfer(src, dst)
            return
        free = [s for s, p in sorted(occ.items()) if p is None]
        if not free:
            raise TaskError("Nenhum slot livre para usar como buffer.")
        buf = free[0]
        self.log(f"→ trocar {a} ↔ {b} (buffer {buf})")
        yield from self.transfer(a, buf)
        yield from self.transfer(b, a)
        yield from self.transfer(buf, b)

    def routine(self) -> Task:
        """Rotina fixa: leva todas as peças de A para B e depois as devolve."""
        self.log("→ rotina fixa: esvaziar A em B e retornar")
        yield from self.go_home()
        moved: list[tuple[str, str]] = []
        for src in sorted(s for s in self.slots if s.startswith("A")):
            if self.occupancy()[src] is None:
                continue
            dst = next((s for s, p in sorted(self.occupancy().items())
                        if s.startswith("B") and p is None), None)
            if dst is None:
                self.log("  área B cheia")
                break
            yield from self.transfer(src, dst)
            moved.append((src, dst))
        yield from self.go_home()
        yield from self.wait(0.5)
        for src, dst in reversed(moved):
            yield from self.transfer(dst, src)
        yield from self.go_home()
        self.log("✓ rotina concluída")

    def joint_demo(self) -> Task:
        """Demonstração original: cada junta individualmente."""
        self.log("→ movimentação individual das sete juntas")
        yield from self.move_joints(self.q_home)
        for i, aid in enumerate(self.actuator_ids):
            lo, hi = self.model.jnt_range[self.joint_ids[i]]
            cmd = self.q_home.copy()
            for frac in (0.35, 0.45):
                cmd[i] = lo + frac * (hi - lo)
                self.log(f"  junta {i + 1}: {cmd[i]:+.3f} rad")
                yield from self.move_joints(cmd, duration=1.0)
            cmd[i] = self.q_home[i]
            yield from self.move_joints(cmd, duration=0.8)
