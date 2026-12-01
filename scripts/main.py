"""Célula de organização com xArm7: IK, pegar/soltar peças e rotina fixa.

Uso:
    python scripts/main.py                    # abre o viewer e executa a rotina fixa
    python scripts/main.py --run "goto 0.4 0 0.3" "swap A1 B2"
    python scripts/main.py --no-auto          # só abre o viewer e espera comandos
    python scripts/main.py --headless --run routine   # sem interface gráfica

Com o viewer aberto, digite comandos no terminal (``help`` lista todos).
"""

from __future__ import annotations

import argparse
import queue
import shlex
import sys
import threading
import time
from pathlib import Path

import mujoco
import numpy as np

from cell import JOINT_NAMES, SortingCell, TaskError

ROOT = Path(__file__).resolve().parents[1]
SCENE_PATH = ROOT / "simulacao" / "inspection_cell.xml"

HELP = """
Comandos (digite no terminal e pressione Enter; vários podem ser enfileirados):
  goto X Y Z        leva o TCP (ponta da garra) até (X, Y, Z) em metros, garra para baixo
  target            leva o TCP até a esfera vermelha (alvo) — arraste-a no viewer
  marker X Y Z      reposiciona a esfera vermelha sem mover o robô
  follow on|off     o robô segue a esfera automaticamente quando ela é solta
  pick SLOT         pega a peça do slot (ex.: pick A1)
  place SLOT        solta a peça que está na garra no slot
  move SRC DST      move a peça de um slot para outro slot vazio (ex.: move A1 B3)
  swap S1 S2        troca as peças de dois slots (usa um slot livre como buffer)
  routine           rotina fixa: leva todas as peças de A para B e devolve
  demo              demonstração original: cada junta individualmente
  home              volta à postura de repouso
  open | close      abre/fecha a garra
  status            mostra TCP, juntas, slots e peça na garra
  stop              cancela a tarefa atual e limpa a fila
  reset             recoloca robô e peças na configuração inicial
  help              mostra esta ajuda
  quit              fecha o programa

Slots: A1 A2 A3 (bandeja azul, y>0) e B1 B2 B3 (bandeja verde, y<0), ordenados
em x crescente. Referência: base do robô na origem, x para a bancada, z para cima.
No viewer: duplo clique na esfera vermelha seleciona; Ctrl + botão direito arrasta.
"""


def load_model():
    if not SCENE_PATH.exists():
        raise FileNotFoundError(f"Cena não encontrada: {SCENE_PATH}")
    # Caminho absoluto: com caminho relativo, algumas versões do MuJoCo
    # resolvem errado o meshdir do arquivo incluído.
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH.resolve()))
    data = mujoco.MjData(model)
    return model, data


def print_joint_table(cell: SortingCell):
    model = cell.model
    print(f"MuJoCo: {mujoco.__version__}")
    print("Juntas e limites lidos do modelo compilado:")
    for name, jid, aid in zip(JOINT_NAMES, cell.joint_ids, cell.actuator_ids):
        low, high = model.jnt_range[jid]
        ctrl_low, ctrl_high = model.actuator_ctrlrange[aid]
        print(f"  {name:7s} | junta [{low: .5f}, {high: .5f}] rad"
              f" | atuador {model.actuator(aid).name} [{ctrl_low: .5f}, {ctrl_high: .5f}]")


def print_status(cell: SortingCell):
    pos, rot = cell.tcp_pose()
    print(f"TCP: ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}) m | eixo z da ferramenta: "
          f"({rot[0, 2]:+.2f}, {rot[1, 2]:+.2f}, {rot[2, 2]:+.2f})")
    print("q:   [" + ", ".join(f"{v:+.3f}" for v in cell.q) + "] rad")
    m = cell.target_marker()
    print(f"Alvo (esfera): ({m[0]:.3f}, {m[1]:.3f}, {m[2]:.3f}) m")
    occ = cell.occupancy()
    print("Slots: " + "  ".join(f"{s}={occ[s] or '—'}" for s in sorted(occ)))
    print(f"Garra: {'segurando ' + cell.held_part() if cell.held_part() else 'vazia'}"
          f" (comando {cell.grip_cmd:.0f}/255)")


class App:
    def __init__(self, cell: SortingCell):
        self.cell = cell
        self.commands: "queue.Queue[str]" = queue.Queue()
        self.task = None
        self.task_name = ""
        self.follow = False
        self.quit = False
        self.interactive = False
        self._marker_last = cell.target_marker()
        self._marker_still_since = 0.0
        self._marker_sent = cell.target_marker()

    # --------------------------------------------------------- comandos
    def parse(self, line: str):
        """Converte uma linha de comando em tarefa (gerador) ou ação imediata."""
        c = self.cell
        try:
            args = shlex.split(line)
        except ValueError as exc:
            raise TaskError(str(exc))
        if not args:
            return None
        cmd, rest = args[0].lower(), args[1:]

        def need(n):
            if len(rest) != n:
                raise TaskError(f"'{cmd}' espera {n} argumento(s). Digite 'help'.")

        def floats():
            need(3)
            try:
                return np.array([float(v.replace(",", ".")) for v in rest])
            except ValueError:
                raise TaskError("Coordenadas inválidas; use números em metros, ex.: goto 0.4 0 0.3")

        if cmd in ("goto", "go"):
            return c.go_to_point(floats())
        if cmd == "target":
            return c.go_to_point(c.target_marker())
        if cmd == "marker":
            c.set_target_marker(floats())
            self._marker_sent = c.target_marker()
            return None
        if cmd == "follow":
            need(1)
            self.follow = rest[0].lower() in ("on", "1", "sim", "true")
            self._marker_sent = c.target_marker()
            print(f"Seguir alvo: {'ligado' if self.follow else 'desligado'}")
            return None
        if cmd == "pick":
            need(1)
            return c.pick(rest[0])
        if cmd == "place":
            need(1)
            return c.place(rest[0])
        if cmd in ("move", "mv"):
            need(2)
            return c.transfer(rest[0], rest[1])
        if cmd == "swap":
            need(2)
            return c.swap(rest[0], rest[1])
        if cmd in ("routine", "rotina"):
            return c.routine()
        if cmd == "demo":
            return c.joint_demo()
        if cmd == "home":
            return c.go_home()
        if cmd == "open":
            return c.gripper(0.0)
        if cmd == "close":
            return c.gripper(255.0)
        if cmd == "status":
            print_status(c)
            return None
        if cmd == "reset":
            self.cancel()
            c.reset()
            self._marker_sent = c.target_marker()
            print("Cena reiniciada.")
            return None
        if cmd == "help":
            print(HELP)
            return None
        if cmd in ("quit", "exit", "sair"):
            self.quit = True
            return None
        raise TaskError(f"Comando desconhecido: '{cmd}'. Digite 'help'.")

    def cancel(self):
        self.task = None
        while not self.commands.empty():
            self.commands.get_nowait()

    def handle_input(self):
        """Processa comandos imediatos e inicia a próxima tarefa da fila."""
        pending = []
        while not self.commands.empty():
            line = self.commands.get_nowait()
            if line.strip().lower() == "stop":
                self.cancel()
                # Congela a referência na posição atual.
                self.cell.q_cmd = self.cell.q.copy()
                print("Tarefa cancelada.")
                pending.clear()
            else:
                pending.append(line)
        for line in pending:
            self.commands.put(line)

        while self.task is None and not self.commands.empty():
            line = self.commands.get_nowait()
            try:
                task = self.parse(line)
            except TaskError as exc:
                print(f"Erro: {exc}")
                continue
            if task is not None:
                self.task, self.task_name = task, line.strip()

    def check_follow(self):
        """No modo 'follow', vai até a esfera quando ela fica parada após ser movida."""
        if not self.follow or self.task is not None:
            return
        m = self.cell.target_marker()
        now = self.cell.data.time
        if np.linalg.norm(m - self._marker_last) > 1e-4:
            self._marker_last = m
            self._marker_still_since = now
            return
        if now - self._marker_still_since > 0.4 and np.linalg.norm(m - self._marker_sent) > 0.01:
            self._marker_sent = m
            self.commands.put("target")

    # ------------------------------------------------------------- laço
    def advance(self):
        """Um passo: avança a tarefa atual (se houver) e a física."""
        if self.task is not None:
            try:
                next(self.task)
            except StopIteration:
                self.task = None
                print(f"✓ {self.task_name}")
                self._prompt()
            except TaskError as exc:
                self.task = None
                print(f"Erro em '{self.task_name}': {exc}")
                self._prompt()
        self.cell.step()

    def _prompt(self):
        if self.interactive:
            print("> ", end="", flush=True)

    def run_headless(self):
        while not self.quit:
            self.handle_input()
            if self.task is None and self.commands.empty():
                break
            self.advance()

    def run_viewer(self):
        import mujoco.viewer

        model, data = self.cell.model, self.cell.data
        # Sem "with": no MuJoCo 4.0 (Linux/Wayland) sair do bloco "with" com o
        # viewer aberto causa segfault; close() explícito + espera curta não.
        viewer = mujoco.viewer.launch_passive(model, data)
        try:
            viewer.cam.lookat[:] = [0.35, 0.0, 0.25]
            viewer.cam.distance = 1.6
            viewer.opt.label = mujoco.mjtLabel.mjLABEL_SELECTION
            frame_dt = 1.0 / 60.0
            wall0, sim0 = time.perf_counter(), data.time
            while viewer.is_running() and not self.quit:
                frame_start = time.perf_counter()
                with viewer.lock():
                    self.handle_input()
                    self.check_follow()
                    # Avança a física até alcançar o relógio de parede (tempo real).
                    target_sim = sim0 + (time.perf_counter() - wall0)
                    n = 0
                    while data.time < target_sim and n < 200:
                        self.advance()
                        n += 1
                    if n == 200:  # computador lento: não acumula atraso
                        wall0, sim0 = time.perf_counter(), data.time
                viewer.sync()
                left = frame_dt - (time.perf_counter() - frame_start)
                if left > 0:
                    time.sleep(left)
        finally:
            viewer.close()
            time.sleep(0.5)


def stdin_reader(app: App):
    while not app.quit:
        try:
            line = input("> ")
        except (EOFError, KeyboardInterrupt):
            break
        if line.strip():
            app.commands.put(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", nargs="*", default=None,
                        help="comandos executados ao iniciar (padrão: routine)")
    parser.add_argument("--no-auto", action="store_true", help="não executa a rotina ao iniciar")
    parser.add_argument("--headless", action="store_true",
                        help="sem viewer: executa os comandos de --run e encerra")
    args = parser.parse_args()

    try:
        model, data = load_model()
        cell = SortingCell(model, data)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        print("Confira se executou ./setup_model.sh e instalou requirements.txt.", file=sys.stderr)
        raise SystemExit(1)

    print_joint_table(cell)
    app = App(cell)
    startup = args.run if args.run is not None else ([] if args.no_auto else ["routine"])
    for line in startup:
        app.commands.put(line)

    if args.headless:
        app.run_headless()
        print_status(cell)
        return

    print(HELP)
    app.interactive = True
    threading.Thread(target=stdin_reader, args=(app,), daemon=True).start()
    app.run_viewer()


if __name__ == "__main__":
    main()
