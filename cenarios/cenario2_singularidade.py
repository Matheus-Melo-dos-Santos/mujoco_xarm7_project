"""Cenário 2 — passagem pela singularidade de fronteira (cotovelo esticado).

O TCP (garra para baixo) sai de x=0.45 m e vai em reta radial até x=0.69 m,
~8 mm além do alcance com essa orientação (x_lim ≈ 0.682 m em z=0.35 m),
e volta. No caminho q4 → q4* ≈ 2.742 rad (cotovelo esticado) e σ_min → 0:
a direção radial da ferramenta "some" (Parte C).

Roda duas vezes, nas mesmas condições:
  - pseudo-inversa pura  (J⁺)
  - DLS com λ variável    λ² = (1 − (σ_min/ε)²) λ_max²  se σ_min < ε

Justificativa de λ: fora da região singular o cenário 1 tem σ_min ≈ 0.17, então
ε = 0.04 deixa o DLS idêntico à pinv no uso normal. Perto de σ_min = 0 o DLS
limita ‖q̇‖ ≲ ‖u‖/(2λ); com ‖u‖ ≈ 0.1 m/s, λ_max = 0.03 dá ≈ 1.7 rad/s,
abaixo do limite de 180°/s (π rad/s). Testado: λ_max ∈ {0.02, 0.03, 0.05},
ε ∈ {0.03, 0.04, 0.06}; 0.03/0.04 teve o menor erro máximo sem trepidação.
Observação: na *saída* da singularidade há um pico de q̇ (~3 rad/s) com
qualquer λ — com o cotovelo totalmente esticado, recuar exige "escolher" o
lado de dobra (bifurcação), que a jacobiana não enxerga em 1ª ordem.

    python cenarios/cenario2_singularidade.py              # figuras + CSV
    python cenarios/cenario2_singularidade.py --ao-vivo    # viewer: pinv e depois DLS
"""

from __future__ import annotations

import numpy as np

from base import (FIG_DIR, ControleCfg, _plt, args_padrao, executar, mostrar,
                  perfil_trapezoidal, salvar_figura)

from cinematica.ikine import ikine_or_raise
from cinematica.robo import Q_HOME, QD_MAX

R_BAIXO = np.array([[-1.0, 0, 0], [0, 1.0, 0], [0, 0, -1.0]])
P0 = np.array([0.45, 0.0, 0.35])
P1 = np.array([0.69, 0.0, 0.35])
VMAX, AMAX = 0.08, 0.15
ESPERA = 0.5
EPS, LAM_MAX, K = 0.04, 0.03, 10.0


def pose(p):
    T = np.eye(4)
    T[:3, :3] = R_BAIXO
    T[:3, 3] = p
    return T


L = float(np.linalg.norm(P1 - P0))
U = (P1 - P0) / L
T_IDA = perfil_trapezoidal(0, L, VMAX, AMAX)[2]
DURACAO = 2 * T_IDA + 3 * ESPERA


def trajetoria(t):
    xd = np.zeros(6)
    if t < ESPERA + T_IDA + ESPERA:
        s, sd, _ = perfil_trapezoidal(t - ESPERA, L, VMAX, AMAX)
        xd[:3] = sd * U
    else:
        s, sd, _ = perfil_trapezoidal(t - 2 * ESPERA - T_IDA, L, VMAX, AMAX)
        s = L - s
        xd[:3] = -sd * U
    return pose(P0 + s * U), xd


def figura_comparacao(regs, arquivo="cenario2_pinv_x_dls"):
    plt = _plt()
    fig, ax = plt.subplots(5, 1, sharex=True, figsize=(11, 11))
    fig.suptitle("Cenário 2 — pseudo-inversa × DLS na singularidade do cotovelo\n"
                 f"(mesma trajetória, K={K} s⁻¹; DLS: ε={EPS}, λ_max={LAM_MAX})",
                 fontsize=12, fontweight="bold")
    estilos = {"pinv": dict(color="#d62728", lw=1.4), "dls": dict(color="#1f77b4", lw=1.6)}
    for nome, reg in regs.items():
        t = reg.arr("t")
        st = estilos[nome]
        rot = "pseudo-inversa" if nome == "pinv" else "DLS"
        ax[0].plot(t, np.max(np.abs(reg.arr("qd_bruto")), axis=1), ls=":", **st, label=f"{rot}: pedida (antes da saturação)")
        ax[0].plot(t, np.max(np.abs(reg.arr("qd")), axis=1), **st, label=f"{rot}: medida")
        ax[1].plot(t, reg.arr("e_p") * 1000, **st, label=rot)
        ax[2].plot(t, reg.arr("w"), **st, label=rot)
        ax[3].plot(t, reg.arr("smin"), **st, label=rot)
        ax[4].plot(t, reg.arr("lam"), **st, label=rot)
        i = int(np.argmin(reg.arr("smin")))
        for a in ax:
            a.axvline(t[i], color=st["color"], ls=":", lw=1)
    ax[0].axhline(QD_MAX[0], color="k", ls="--", lw=1, label="limite 180°/s")
    ax[0].set_yscale("log")
    ax[0].set_ylabel("max_i |q̇_i| [rad/s]")
    ax[1].set_ylabel("‖e_p‖ [mm]")
    ax[2].set_ylabel("w")
    ax[3].set_ylabel("σ_min")
    ax[3].axhline(EPS, color="k", ls="--", lw=1, label="ε (DLS ativo abaixo)")
    ax[4].set_ylabel("λ")
    ax[4].set_xlabel("tempo [s]")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{arquivo}.png", dpi=110)
    plt.close(fig)
    print(f"  figura: figuras/{arquivo}.png")


def main():
    a = args_padrao(__doc__)
    q0 = ikine_or_raise(pose(P0), q0=Q_HOME)
    regs = {}
    for metodo in ("pinv", "dls"):
        cfg = ControleCfg(metodo=metodo, K=K, eps=EPS, lam_max=LAM_MAX)
        nome = f"Cenário 2 — {'pseudo-inversa' if metodo == 'pinv' else 'DLS'}"
        if a.viewer:
            print(f"\n>>> {nome}")
        reg = executar(nome, trajetoria, DURACAO, q0, cfg, viewer=a.viewer, ao_vivo=a.ao_vivo)
        print(reg.resumo())
        salvar_figura(reg, f"{nome} — reta radial x: {P0[0]} → {P1[0]} → {P0[0]} m (z={P0[2]} m)",
                      f"cenario2_{metodo}")
        regs[metodo] = reg
    figura_comparacao(regs)
    if a.mostrar:
        mostrar(["cenario2_pinv", "cenario2_dls", "cenario2_pinv_x_dls"])


if __name__ == "__main__":
    main()
