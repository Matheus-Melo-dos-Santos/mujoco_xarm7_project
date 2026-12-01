"""Infraestrutura comum dos cenários: execução, registro, CSV e figuras.

Tudo o que vai para os gráficos é **medido no simulador** (q, q̇, pose e
velocidade do TCP lidas do MjData); do modelo vêm apenas as referências
(x_d, ẋ_d) e as métricas w(t), σ_min(t) avaliadas no q medido.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from cinematica.controle import ControleCfg, resolved_rate  # noqa: E402
from cinematica.jacobiana import elipsoide_velocidade, jacobiana  # noqa: E402
from cinematica.robo import Q_MAX, Q_MIN, QD_MAX  # noqa: E402
from simulacao.sim import Sim, desenhar_elipsoide, desenhar_ponto  # noqa: E402

FIG_DIR = ROOT / "figuras"
CORES = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2"]
DT_CONTROLE = 0.01  # controle a 100 Hz (segurador de ordem zero entre amostras)


# ================================================================ trajetórias
def perfil_trapezoidal(t: float, L: float, vmax: float, amax: float):
    """Posição s(t) e velocidade ṡ(t) de um perfil trapezoidal de comprimento L."""
    ta = vmax / amax
    if L < vmax * ta:  # perfil triangular
        ta = np.sqrt(L / amax)
        vmax = amax * ta
    tc = (L - vmax * ta) / vmax
    T = 2 * ta + tc
    if t <= 0:
        return 0.0, 0.0, T
    if t < ta:
        return 0.5 * amax * t * t, amax * t, T
    if t < ta + tc:
        return 0.5 * amax * ta * ta + vmax * (t - ta), vmax, T
    if t < T:
        r = T - t
        return L - 0.5 * amax * r * r, amax * r, T
    return L, 0.0, T


# ================================================================== registro
@dataclass
class Registro:
    nome: str
    t: list = field(default_factory=list)
    q: list = field(default_factory=list)
    qd: list = field(default_factory=list)          # medido
    qd_cmd: list = field(default_factory=list)      # comandado (após saturação)
    qd_bruto: list = field(default_factory=list)    # antes da saturação
    p_d: list = field(default_factory=list)
    p: list = field(default_factory=list)           # medido
    v_d: list = field(default_factory=list)
    v: list = field(default_factory=list)           # medido (‖v‖ linear)
    e_p: list = field(default_factory=list)
    e_o: list = field(default_factory=list)
    w: list = field(default_factory=list)
    smin: list = field(default_factory=list)
    lam: list = field(default_factory=list)
    escala: list = field(default_factory=list)
    lim: list = field(default_factory=list)

    def arr(self, k):
        return np.asarray(getattr(self, k))

    def salvar_csv(self, caminho: Path):
        cols = {"t": self.arr("t")[:, None]}
        for k, n in (("q", 7), ("qd", 7), ("qd_cmd", 7), ("qd_bruto", 7)):
            cols.update({f"{k}{i + 1}": self.arr(k)[:, i:i + 1] for i in range(n)})
        for k in ("p_d", "p"):
            cols.update({f"{k}_{c}": self.arr(k)[:, i:i + 1] for i, c in enumerate("xyz")})
        for k in ("v_d", "v", "e_p", "e_o", "w", "smin", "lam", "escala"):
            cols[k] = self.arr(k)[:, None]
        M = np.hstack(list(cols.values()))
        np.savetxt(caminho, M, delimiter=",", header=",".join(cols), comments="", fmt="%.6g")

    def resumo(self) -> str:
        qd = np.abs(self.arr("qd"))
        return (f"[{self.nome}] duração {self.t[-1]:.2f} s | ‖e_p‖ máx {max(self.e_p) * 1000:.2f} mm, "
                f"RMS {np.sqrt(np.mean(np.square(self.e_p))) * 1000:.2f} mm | "
                f"|q̇| máx {np.degrees(qd.max()):.1f}°/s (junta {np.argmax(qd.max(axis=0)) + 1}) | "
                f"w mín {min(self.w):.4f} | σ_min mín {min(self.smin):.4f} | "
                f"saturação em {100 * np.mean(np.array(self.escala) < 1):.0f}% do tempo")


# ================================================================== execução
def executar(nome, trajetoria, duracao, q_inicial, cfg: ControleCfg, qd0_fn=None,
             viewer=False, ao_vivo=False, marcas_fn=None, extra_fn=None) -> Registro:
    """Roda um cenário no simulador com as juntas em modo velocidade.

    ``trajetoria(t) -> (T_d 4×4, ẋ_d 6)`` dá a referência no espaço da ferramenta.
    ``qd0_fn(q) -> q̇₀`` (opcional) é a tarefa no espaço nulo.
    ``extra_fn(sim, t)`` (opcional) roda a cada controle (ex.: mover o alvo).
    """
    sim = Sim("velocidade")
    sim.set_q(q_inicial)
    reg = Registro(nome)
    n_ctrl = max(1, int(round(DT_CONTROLE / sim.dt)))
    qd_cmd = np.zeros(7)

    v = vivo = None
    if viewer:
        from mujoco import viewer as mjviewer
        v = mjviewer.launch_passive(sim.model, sim.data)
        v.cam.lookat[:] = [0.4, 0.0, 0.3]
        v.cam.distance = 1.7
        v.cam.azimuth, v.cam.elevation = 150, -20
        if ao_vivo:
            vivo = PainelAoVivo(nome)
    trilha: list[np.ndarray] = []
    wall0 = time.perf_counter()
    ultimo_plot = 0.0
    k = 0
    try:
        while sim.t <= duracao:
            if v is not None and not v.is_running():
                break
            if k % n_ctrl == 0:
                t = sim.t
                if extra_fn is not None:
                    extra_fn(sim, t)
                T_d, xd_d = trajetoria(t)
                q = sim.q()
                qd0 = qd0_fn(q) if qd0_fn is not None else None
                out = resolved_rate(q, T_d, xd_d, cfg, qd0)
                qd_cmd = out.qd
                # ---- medição no simulador (cinemática atualizada para o q atual)
                mujoco.mj_forward(sim.model, sim.data)
                Tm = sim.tcp_pose()
                vm = sim.tcp_vel()
                reg.t.append(t)
                reg.q.append(q)
                reg.qd.append(sim.qd())
                reg.qd_cmd.append(qd_cmd.copy())
                reg.qd_bruto.append(out.qd_bruto)
                reg.p_d.append(T_d[:3, 3].copy())
                reg.p.append(Tm[:3, 3].copy())
                reg.v_d.append(float(np.linalg.norm(xd_d[:3])))
                reg.v.append(float(np.linalg.norm(vm[:3])))
                e = out.erro
                reg.e_p.append(float(np.linalg.norm(T_d[:3, 3] - Tm[:3, 3])))
                reg.e_o.append(float(np.linalg.norm(e[3:])) if len(e) > 3 else 0.0)
                reg.w.append(out.w)
                reg.smin.append(out.sigma_min)
                reg.lam.append(out.lam)
                reg.escala.append(out.escala)
                reg.lim.append(out.no_limite.any())
                if v is not None:
                    trilha.append(Tm[:3, 3].copy())
            sim.step(qd_cmd=qd_cmd)
            k += 1

            if v is not None and k % 8 == 0:  # ~60 Hz de vídeo
                with v.lock():
                    v.user_scn.ngeom = 0
                    J = jacobiana(sim.q())
                    s, U = elipsoide_velocidade(J)
                    desenhar_elipsoide(v, sim.data.site_xpos[sim.tcp], s, U)
                    desenhar_ponto(v, reg.p_d[-1], 0.01, (1, 0.2, 0.2, 0.9))
                    for p in trilha[::5][-150:]:
                        desenhar_ponto(v, p, 0.004, (1.0, 0.85, 0.1, 0.9))
                v.sync()
                if vivo is not None and time.perf_counter() - ultimo_plot > 0.25:
                    vivo.atualizar(reg)
                    ultimo_plot = time.perf_counter()
                atraso = sim.t - (time.perf_counter() - wall0)
                if atraso > 0:
                    time.sleep(atraso)
    finally:
        if v is not None:
            if vivo is not None:
                vivo.atualizar(reg)
            # Mantém o viewer aberto até o usuário fechar (útil para o vídeo).
            print(reg.resumo())
            print("Cenário concluído — feche a janela do viewer para continuar.")
            while v.is_running():
                with v.lock():
                    sim.step(qd_cmd=np.zeros(7))
                v.sync()
                if vivo is not None:
                    vivo.fig.canvas.flush_events()  # mantém a janela do gráfico responsiva
                time.sleep(sim.dt * 8)
            v.close()
            time.sleep(0.5)
    return reg


# =================================================================== figuras
def _plt():
    import matplotlib.pyplot as plt
    return plt


def montar_figura(nome: str, titulo: str):
    """Figura de 3 painéis (6 eixos) com tempo compartilhado; devolve (fig, eixos)."""
    plt = _plt()
    fig, ax = plt.subplots(6, 1, sharex=True, figsize=(11, 13),
                           gridspec_kw={"height_ratios": [1.2, 1.2, 1.2, 0.8, 0.8, 1.0]})
    fig.suptitle(titulo, fontsize=13, fontweight="bold")
    ax[0].set_ylabel("q [rad]")
    ax[0].set_title("① Juntas — posição (limites finitos tracejados; J1/J3/J5/J7: ±360°)", fontsize=10, loc="left")
    ax[1].set_ylabel("q̇ [rad/s]")
    ax[1].set_title("① Juntas — velocidade medida (limite ±180°/s tracejado)", fontsize=10, loc="left")
    ax[2].set_ylabel("posição [m]")
    ax[2].set_title("② Efetuador — posição desejada (tracejada) × medida (contínua)", fontsize=10, loc="left")
    ax[3].set_ylabel("‖v‖ [m/s]")
    ax[3].set_title("② Efetuador — ‖v‖ desejada × medida", fontsize=10, loc="left")
    ax[4].set_ylabel("‖e_p‖ [mm]")
    ax[4].set_title("② Erro de rastreamento", fontsize=10, loc="left")
    ax[5].set_ylabel("w")
    ax[5].set_title("③ Manipulabilidade w(t) e σ_min(t)", fontsize=10, loc="left")
    ax[5].set_xlabel("tempo [s]")
    for a in ax:
        a.grid(alpha=0.3)
    return fig, ax


def desenhar_dados(fig, ax, reg: Registro, marcas=None):
    t = reg.arr("t")
    if len(t) < 2:
        return
    q, qd = reg.arr("q"), reg.arr("qd")
    for a in ax:
        for ln in list(a.lines) + list(a.collections) + list(a.texts):
            ln.remove()
        if a.get_legend():
            a.get_legend().remove()
    ax5b = getattr(fig, "_ax5b", None)
    if ax5b is None:
        ax5b = ax[5].twinx()
        ax5b.set_ylabel("σ_min", color="#d62728")
        fig._ax5b = ax5b
    ax4b = getattr(fig, "_ax4b", None)
    if ax4b is None:
        ax4b = ax[4].twinx()
        ax4b.set_ylabel("‖e_o‖ [°]", color="#7f7f7f")
        fig._ax4b = ax4b
    for a in (ax4b, ax5b):
        for ln in list(a.lines):
            ln.remove()

    for i in range(7):
        ax[0].plot(t, q[:, i], color=CORES[i], lw=1.4, label=f"q{i + 1}")
        if Q_MAX[i] < 2 * np.pi - 1e-3:
            ax[0].axhline(Q_MAX[i], color=CORES[i], ls="--", lw=0.9)
            ax[0].axhline(Q_MIN[i], color=CORES[i], ls="--", lw=0.9)
        ax[1].plot(t, qd[:, i], color=CORES[i], lw=1.2, label=f"q̇{i + 1}")
    ax[1].axhline(QD_MAX[0], color="k", ls="--", lw=1)
    ax[1].axhline(-QD_MAX[0], color="k", ls="--", lw=1)
    ax[0].legend(ncol=7, fontsize=8, loc="upper right")
    ax[1].legend(ncol=7, fontsize=8, loc="upper right")

    p_d, p = reg.arr("p_d"), reg.arr("p")
    for i, c in enumerate("xyz"):
        ax[2].plot(t, p_d[:, i], ls="--", color=CORES[i], lw=1.4)
        ax[2].plot(t, p[:, i], color=CORES[i], lw=1.4, label=f"{c}")
    ax[2].legend(ncol=3, fontsize=8, loc="upper right")
    ax[3].plot(t, reg.arr("v_d"), "k--", lw=1.4, label="desejada")
    ax[3].plot(t, reg.arr("v"), color="#1f77b4", lw=1.4, label="medida")
    ax[3].legend(fontsize=8, loc="upper right")
    ax[4].plot(t, reg.arr("e_p") * 1000, color="#2ca02c", lw=1.4, label="‖e_p‖")
    ax4b.plot(t, np.degrees(reg.arr("e_o")), color="#7f7f7f", lw=1.0, label="‖e_o‖")
    ax[5].plot(t, reg.arr("w"), color="#1f77b4", lw=1.6, label="w")
    ax5b.plot(t, reg.arr("smin"), color="#d62728", lw=1.4, label="σ_min")
    ax[5].legend(loc="upper left", fontsize=8)
    ax5b.legend(loc="upper right", fontsize=8)

    # Intervalos com saturação de velocidade (escalonamento ativo)
    sat = reg.arr("escala") < 0.999
    if sat.any():
        for a in ax:
            a.fill_between(t, 0, 1, where=sat, color="orange", alpha=0.15,
                           transform=a.get_xaxis_transform(), lw=0)
    for tm, rotulo in (marcas or []):
        for a in ax:
            a.axvline(tm, color="k", ls=":", lw=1.2)
        ax[0].text(tm, ax[0].get_ylim()[1], f" {rotulo}", fontsize=8, va="top")
    for a in list(ax) + [ax4b, ax5b]:
        a.relim()
        a.autoscale_view()


def marcas_padrao(reg: Registro):
    t = reg.arr("t")
    i = int(np.argmin(reg.arr("smin")))
    marcas = [(t[i], f"σ_min mín = {reg.smin[i]:.3f}")]
    sat = np.flatnonzero(reg.arr("escala") < 0.999)
    if len(sat):
        marcas.append((t[sat[0]], "início saturação q̇"))
    return marcas


def salvar_figura(reg: Registro, titulo: str, arquivo: str, marcas=None):
    plt = _plt()
    fig, ax = montar_figura(reg.nome, titulo)
    desenhar_dados(fig, ax, reg, marcas if marcas is not None else marcas_padrao(reg))
    fig.tight_layout()
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / f"{arquivo}.png", dpi=110)
    plt.close(fig)
    reg.salvar_csv(FIG_DIR / f"{arquivo}.csv")
    print(f"  figura: figuras/{arquivo}.png  |  dados: figuras/{arquivo}.csv")


class PainelAoVivo:
    """Os mesmos 3 painéis, atualizados durante a simulação (ao lado do viewer)."""

    def __init__(self, nome):
        plt = _plt()
        plt.ion()
        self.plt = plt
        self.fig, self.ax = montar_figura(nome, f"{nome} — ao vivo (dados do simulador)")
        self.fig.set_size_inches(8, 10)
        self.fig.tight_layout()
        plt.show(block=False)

    def atualizar(self, reg):
        desenhar_dados(self.fig, self.ax, reg)
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()


def args_padrao(descricao: str):
    import argparse
    ap = argparse.ArgumentParser(description=descricao)
    ap.add_argument("--viewer", action="store_true", help="mostra no viewer do MuJoCo em tempo real")
    ap.add_argument("--ao-vivo", action="store_true", help="com --viewer: gráficos atualizados ao vivo")
    ap.add_argument("--mostrar", action="store_true", help="abre as figuras ao final")
    a = ap.parse_args()
    if a.ao_vivo:
        a.viewer = True
    if not (a.viewer or a.mostrar):
        import matplotlib
        matplotlib.use("Agg")
    return a


def mostrar(arquivos):
    plt = _plt()
    import matplotlib.image as mpimg
    for arq in arquivos:
        img = mpimg.imread(FIG_DIR / f"{arq}.png")
        f = plt.figure(figsize=(9, 11))
        plt.imshow(img)
        plt.axis("off")
        f.tight_layout()
    plt.ioff()
    plt.show()
