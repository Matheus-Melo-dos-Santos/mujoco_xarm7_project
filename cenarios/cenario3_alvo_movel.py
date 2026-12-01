"""Cenário 3 — seguir um alvo móvel sobre as bandejas + redundância (espaço nulo).

Ligação com o Projeto 1: na célula de organização, a peça pode chegar em
movimento (esteira) e a garra precisa acompanhá-la antes de agarrar. O alvo
(esfera vermelha) percorre um círculo de raio 0.15 m sobre a bancada a 0.11 m/s;
o TCP deve segui-lo com a garra para baixo.

Por que exige controle de velocidade: a referência muda continuamente; resolver
IK ponto-a-ponto e mandar posições gera atraso e degraus. Com resolved-rate
o robô recebe ẋ_d do alvo (feedforward) + correção K·e, a cada 10 ms.

Uso da redundância (7 juntas, 6 restrições): q̇₀ = k₀ ∇_q w é projetado no
espaço nulo, aumentando a manipulabilidade sem afetar a ferramenta. O cenário
roda **sem** e **com** essa tarefa secundária e compara w(t), partindo de uma
postura válida porém ruim: a solução de IK de menor w para a pose inicial
(cotovelo "girado"; mesma pose da ferramenta).

    python cenarios/cenario3_alvo_movel.py               # figuras + CSV
    python cenarios/cenario3_alvo_movel.py --ao-vivo     # viewer + gráficos ao vivo
    python cenarios/cenario3_alvo_movel.py --interativo  # arraste a esfera no viewer (Ctrl+botão dir.)
"""

from __future__ import annotations

import sys
import time

import numpy as np

from base import (FIG_DIR, ControleCfg, _plt, executar, mostrar, salvar_figura)

from cinematica.controle import gradiente_w, resolved_rate
from cinematica.ikine import ikine_or_raise, ikine_solucoes
from cinematica.jacobiana import jacobiana, manipulabilidade
from cinematica.robo import Q_HOME

R_BAIXO = np.array([[-1.0, 0, 0], [0, 1.0, 0], [0, 0, -1.0]])
CENTRO = np.array([0.45, 0.0, 0.30])
RAIO = 0.15
PERIODO = 8.5                 # s por volta → v = 2πR/T ≈ 0.11 m/s
VOLTAS = 2
ENTRADA = 1.0                 # s para acelerar o alvo suavemente
K0 = 25.0                     # ganho da tarefa no espaço nulo (‖P∇w‖≈0.03 → ~0.8 rad/s)
DURACAO = ENTRADA + VOLTAS * PERIODO


def fase(t):
    """Ângulo do alvo com rampa suave de velocidade (evita degrau em ẋ_d)."""
    om = 2 * np.pi / PERIODO
    if t < 0:
        return 0.0, 0.0
    if t < ENTRADA:
        return 0.5 * om * t * t / ENTRADA, om * t / ENTRADA
    return 0.5 * om * ENTRADA + om * (t - ENTRADA), om


def alvo(t):
    th, thd = fase(t)
    p = CENTRO + RAIO * np.array([np.cos(th) - 1.0, np.sin(th), 0.0])
    v = RAIO * thd * np.array([-np.sin(th), np.cos(th), 0.0])
    return p, v


def pose(p):
    T = np.eye(4)
    T[:3, :3] = R_BAIXO
    T[:3, 3] = p
    return T


def trajetoria(t):
    p, v = alvo(t)
    xd = np.zeros(6)
    xd[:3] = v
    return pose(p), xd


def postura_inicial_ruim(T):
    """Entre as soluções de IK do mesmo ramo de punho (q6 > 0), a de menor w."""
    sols = [s.q for s in ikine_solucoes(T, n_sementes=60) if s.q[5] > 0]
    return min(sols, key=lambda q: manipulabilidade(jacobiana(q))["w"])


def mover_esfera(sim, t):
    sim.data.mocap_pos[0] = alvo(t)[0]


def figura_comparacao(regs, arquivo="cenario3_espaco_nulo"):
    plt = _plt()
    fig, ax = plt.subplots(3, 1, sharex=True, figsize=(11, 7.5))
    fig.suptitle("Cenário 3 — seguir alvo móvel: sem × com otimização de w no espaço nulo\n"
                 f"(q̇₀ = k₀∇w, k₀={K0}; mesma trajetória da ferramenta)", fontsize=12, fontweight="bold")
    for nome, reg, cor in (("sem espaço nulo", regs["sem"], "#d62728"), ("com espaço nulo", regs["com"], "#1f77b4")):
        t = reg.arr("t")
        ax[0].plot(t, reg.arr("w"), color=cor, lw=1.6, label=nome)
        ax[1].plot(t, reg.arr("smin"), color=cor, lw=1.6, label=nome)
        ax[2].plot(t, reg.arr("e_p") * 1000, color=cor, lw=1.4, label=nome)
    ax[0].set_ylabel("w")
    ax[1].set_ylabel("σ_min")
    ax[2].set_ylabel("‖e_p‖ [mm]")
    ax[2].set_xlabel("tempo [s]")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{arquivo}.png", dpi=110)
    plt.close(fig)
    print(f"  figura: figuras/{arquivo}.png")


def interativo():
    """Jog cartesiano: o TCP segue a esfera arrastada no viewer, em modo velocidade."""
    from mujoco import viewer as mjviewer

    from simulacao.sim import Sim, desenhar_elipsoide
    from cinematica.jacobiana import elipsoide_velocidade, jacobiana

    sim = Sim("velocidade")
    sim.set_q(ikine_or_raise(pose(CENTRO), q0=Q_HOME))
    sim.data.mocap_pos[0] = CENTRO
    cfg = ControleCfg(metodo="dls", K=3.0)
    print("Arraste a esfera vermelha: duplo clique nela, depois Ctrl + botão direito.\n"
          "O TCP a segue por resolved-rate (DLS + ∇w no espaço nulo). Feche a janela para sair.")
    v = mjviewer.launch_passive(sim.model, sim.data)
    v.cam.lookat[:] = [0.4, 0.0, 0.3]
    v.cam.distance = 1.7
    wall0 = time.perf_counter()
    k = 0
    qd = np.zeros(7)
    try:
        while v.is_running():
            with v.lock():
                for _ in range(8):
                    if k % 5 == 0:
                        alvo_p = sim.data.mocap_pos[0].copy()
                        out = resolved_rate(sim.q(), pose(alvo_p), np.zeros(6), cfg,
                                            qd0=K0 * gradiente_w(sim.q()))
                        qd = out.qd
                        if k % 250 == 0:
                            print(f"\r alvo ({alvo_p[0]:.3f}, {alvo_p[1]:.3f}, {alvo_p[2]:.3f}) | "
                                  f"‖e‖={np.linalg.norm(out.erro[:3]) * 1000:6.1f} mm | w={out.w:.4f} | "
                                  f"σ_min={out.sigma_min:.3f} | λ={out.lam:.3f}   ", end="", flush=True)
                    sim.step(qd_cmd=qd)
                    k += 1
                v.user_scn.ngeom = 0
                s, U = elipsoide_velocidade(jacobiana(sim.q()))
                desenhar_elipsoide(v, sim.data.site_xpos[sim.tcp], s, U)
            v.sync()
            atraso = sim.t - (time.perf_counter() - wall0)
            if atraso > 0:
                time.sleep(atraso)
    finally:
        v.close()
        time.sleep(0.5)
        print()


def main():
    if "--interativo" in sys.argv:
        interativo()
        return
    from base import args_padrao
    a = args_padrao(__doc__)
    p0, _ = alvo(0.0)
    q0 = postura_inicial_ruim(pose(p0))
    print(f"Postura inicial: q = {np.round(q0, 2)} (w = {manipulabilidade(jacobiana(q0))['w']:.4f})")
    regs = {}
    for chave, qd0_fn in (("sem", None), ("com", lambda q: K0 * gradiente_w(q))):
        nome = f"Cenário 3 — alvo móvel, {chave} espaço nulo"
        cfg = ControleCfg(metodo="dls", K=10.0)
        reg = executar(nome, trajetoria, DURACAO, q0, cfg, qd0_fn=qd0_fn,
                       viewer=a.viewer, ao_vivo=a.ao_vivo, extra_fn=mover_esfera)
        print(reg.resumo())
        salvar_figura(reg, f"{nome}\ncírculo R={RAIO} m em z={CENTRO[2]} m, "
                           f"v≈{2 * np.pi * RAIO / PERIODO:.2f} m/s, DLS, K=10 s⁻¹",
                      f"cenario3_{chave}_espaco_nulo", marcas=[(ENTRADA, "alvo em v constante"),
                                                                (ENTRADA + PERIODO, "1 volta")])
        regs[chave] = reg
    figura_comparacao(regs)
    if a.mostrar:
        mostrar(["cenario3_com_espaco_nulo", "cenario3_espaco_nulo"])


if __name__ == "__main__":
    main()
