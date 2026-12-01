"""Demonstrações no viewer do MuJoCo para o vídeo (Partes A, B e C).

    python simulacao/demos.py fk             # FK: esfera verde = fkine(q) sobre o TCP do simulador
    python simulacao/demos.py ik             # IK: várias soluções para a MESMA pose da garra
    python simulacao/demos.py singularidade  # cotovelo esticado + elipsoide achatando
    python simulacao/demos.py interna        # singularidade interna (eixos 1‖3, q2 = 0)

O braço é movido em modo posição (servos do Menagerie) entre as configurações;
o elipsoide azul é o de velocidade linear com orientação fixa, desenhado no TCP.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from mujoco import viewer as mjviewer  # noqa: E402

from cinematica.fkine import fkine, rot_error_deg  # noqa: E402
from cinematica.ikine import ikine_solucoes  # noqa: E402
from cinematica.jacobiana import elipsoide_velocidade, jacobiana, manipulabilidade  # noqa: E402
from cinematica.robo import Q_HOME, Q_MAX, Q_MIN  # noqa: E402
from cinematica.singularidades import Q4_COTOVELO, Q_INTERNA, direcao_perdida  # noqa: E402
from simulacao.sim import Sim, desenhar_elipsoide, desenhar_ponto  # noqa: E402


class Demo:
    def __init__(self):
        self.sim = Sim("posicao")
        self.v = mjviewer.launch_passive(self.sim.model, self.sim.data)
        self.v.cam.lookat[:] = [0.35, 0.0, 0.4]
        self.v.cam.distance = 1.9
        self.v.cam.azimuth, self.v.cam.elevation = 120, -15
        self.marcadores: list = []
        self.escala_elipsoide = 0.4

    def ativo(self):
        return self.v.is_running()

    def desenhar(self):
        s = self.sim
        with self.v.lock():
            self.v.user_scn.ngeom = 0
            sv, U = elipsoide_velocidade(jacobiana(s.q()))
            desenhar_elipsoide(self.v, s.data.site_xpos[s.tcp], sv, U, escala=self.escala_elipsoide)
            for p, r, cor in self.marcadores:
                desenhar_ponto(self.v, p, r, cor)
        self.v.sync()

    def mover(self, q_alvo, duracao=2.0):
        """Interpolação suave em modo posição, em tempo real."""
        s = self.sim
        q0 = s.data.ctrl[s.aids].copy()
        n = int(duracao / s.dt)
        t0 = time.perf_counter()
        for k in range(1, n + 1):
            if not self.ativo():
                return
            u = k / n
            b = u * u * (3 - 2 * u)
            s.step(q_cmd=q0 + b * (np.asarray(q_alvo) - q0))
            if k % 8 == 0:
                self.desenhar()
                atraso = k * s.dt - (time.perf_counter() - t0)
                if atraso > 0:
                    time.sleep(atraso)

    def esperar(self, segundos):
        s = self.sim
        t0 = time.perf_counter()
        k = 0
        while self.ativo() and time.perf_counter() - t0 < segundos:
            s.step(q_cmd=s.data.ctrl[s.aids].copy())
            k += 1
            if k % 8 == 0:
                self.desenhar()
                time.sleep(max(0.0, k * s.dt - (time.perf_counter() - t0)))

    def fechar(self):
        print("Feche a janela do viewer para sair.")
        while self.ativo():
            self.esperar(0.5)
        self.v.close()
        time.sleep(0.5)


def demo_fk(d: Demo):
    print("FK: esfera verde = posição calculada por fkine(q); o TCP do simulador deve coincidir.")
    rng = np.random.default_rng(3)
    lim_lo = np.maximum(Q_MIN, -2.0)
    lim_hi = np.minimum(Q_MAX, 2.0)
    for k in range(6):
        q = Q_HOME if k == 0 else rng.uniform(lim_lo, lim_hi)
        q[1] = np.clip(q[1], -1.0, 0.6)   # evita bater na bancada/chão na demo
        q[3] = np.clip(q[3], 0.5, 2.5)
        T = fkine(q)
        d.marcadores = [(T[:3, 3], 0.02, (0.1, 0.9, 0.2, 0.6))]
        d.mover(q, 2.0)
        d.esperar(0.6)
        mujoco.mj_forward(d.sim.model, d.sim.data)
        T_sim = d.sim.tcp_pose()
        T_q = fkine(d.sim.q())
        print(f"  q = {np.round(d.sim.q(), 2)} | fkine × simulador: "
              f"{np.linalg.norm(T_q[:3, 3] - T_sim[:3, 3]) * 1000:.1e} mm, "
              f"{rot_error_deg(T_q[:3, :3], T_sim[:3, :3]):.1e}°")


def demo_ik(d: Demo):
    R = np.array([[-1.0, 0, 0], [0, 1.0, 0], [0, 0, -1.0]])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [0.45, 0.0, 0.45]
    sols = [s for s in ikine_solucoes(T, n_sementes=60) if abs(s.q[1]) < 1.6]
    # Mostra no máximo 5, privilegiando diversidade (ramos de punho diferentes primeiro)
    sols = sorted(sols, key=lambda s: (s.q[5] < 0, np.linalg.norm(s.q - Q_HOME)))[:3] + \
        [s for s in sols if s.q[5] < 0][:2]
    print(f"IK: {len(sols)} soluções para a MESMA pose (esfera vermelha = TCP desejado, garra para baixo)")
    d.marcadores = [(T[:3, 3], 0.02, (1, 0.2, 0.2, 0.8))]
    for i, s in enumerate(sols, start=1):
        ramo = "punho normal (q6>0)" if s.q[5] > 0 else "punho invertido (q6<0)"
        w = manipulabilidade(jacobiana(s.q))["w"]
        print(f"  solução {i}: q = {np.round(s.q, 2)}  {ramo}, w={w:.4f}")
        d.mover(Q_HOME, 1.5)
        d.mover(s.q, 2.5)
        d.esperar(1.5)
    print("  Escolha no ikine(): parte da postura atual (q0) e o espaço nulo puxa para o repouso →"
          " a solução mais próxima é a usada.")


def demo_singularidade(d: Demo):
    print("Singularidade de FRONTEIRA: cotovelo esticado (q4 → q4* = %.3f rad)" % Q4_COTOVELO)
    q = np.array([0.0, 0.3, 0.0, 1.6, 0.0, 1.2, 0.0])
    d.mover(q, 2.0)
    for q4 in np.linspace(1.6, Q4_COTOVELO, 6):
        q[3] = q4
        d.mover(q, 1.2)
        m = manipulabilidade(jacobiana(d.sim.q()))
        sv, _ = elipsoide_velocidade(jacobiana(d.sim.q()))
        print(f"  q4 = {d.sim.q()[3]:.3f} | w = {m['w']:.4f} | σ_min = {m['sigma_min']:.4f} | "
              f"semi-eixos (orient. fixa) = {np.round(sv, 3)}")
        d.esperar(0.5)
    s, u = direcao_perdida(d.sim.q())
    print(f"  Direção perdida: v = {np.round(u[:3], 2)} (radial, ombro→punho), ω = {np.round(u[3:], 2)}")
    print("  O elipsoide achata nessa direção: a garra não consegue se afastar mais da base.")


def demo_interna(d: Demo):
    print("Singularidade INTERNA: q2 = 0 (eixos 1 e 3 colineares) e eixos 1, 5, 7 concorrentes")
    print(f"  q = {np.round(Q_INTERNA, 3)}  (q = 0 também é singular, mas a garra entra na bancada)")
    q = Q_INTERNA.copy()
    q[5] = 0.6
    d.mover(q, 2.5)
    for q6 in np.linspace(0.6, Q_INTERNA[5], 5):
        q[5] = q6
        d.mover(q, 1.0)
        mujoco.mj_forward(d.sim.model, d.sim.data)
        m = manipulabilidade(jacobiana(d.sim.q()))
        print(f"  q6 = {d.sim.q()[5]:+.3f} | w = {m['w']:.5f} | σ_min = {m['sigma_min']:.5f}")
        d.esperar(0.4)
    s, u = direcao_perdida(d.sim.q())
    print(f"  direção perdida: v = {np.round(u[:3], 2)}, ω = {np.round(u[3:], 2)}")
    print("  Dentro do espaço de trabalho (não é borda): a ferramenta perde uma combinação de")
    print("  translação lateral (y) + rotação — os eixos alinhados 'gastam' juntas no mesmo movimento.")
    d.esperar(2.0)


DEMOS = {"fk": demo_fk, "ik": demo_ik, "singularidade": demo_singularidade, "interna": demo_interna}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in DEMOS:
        print(__doc__)
        raise SystemExit(1)
    demo = Demo()
    try:
        DEMOS[sys.argv[1]](demo)
        demo.fechar()
    except KeyboardInterrupt:
        demo.v.close()
