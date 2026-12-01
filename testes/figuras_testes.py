"""Figuras das Partes A, B e C.1 (geradas pelos testes; ``--mostrar`` abre a janela)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

FIG = Path(__file__).resolve().parents[1] / "figuras"
MOSTRAR = "--mostrar" in sys.argv


def _plt():
    import matplotlib
    if not MOSTRAR:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _fim(plt, fig, nome):
    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{nome}.png", dpi=110)
    print(f"  figura: figuras/{nome}.png")
    if MOSTRAR:
        plt.show()
    plt.close(fig)


def fig_fkine(nomes, e_pos_mm, e_ori_deg):
    plt = _plt()
    fig, ax = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True)
    x = np.arange(len(nomes))
    ax[0].bar(x, e_pos_mm, color="#1f77b4")
    ax[0].axhline(1.0, color="r", ls="--", label="critério: 1 mm")
    ax[0].set_ylabel("erro de posição [mm]")
    ax[1].bar(x, e_ori_deg, color="#ff7f0e")
    ax[1].axhline(0.5, color="r", ls="--", label="critério: 0,5°")
    ax[1].set_ylabel("erro de orientação [°]\n∠(R_calcᵀ R_sim)")
    for a in ax:
        a.set_yscale("log")
        a.grid(alpha=0.3, axis="y")
        a.legend(loc="center right")
    ax[1].set_xticks(x, nomes, rotation=45, ha="right")
    fig.suptitle(f"Parte A — fkine (DH modificado) × simulador MuJoCo, {len(nomes)} configurações\n"
                 f"máx: {np.max(e_pos_mm):.1e} mm, {np.max(e_ori_deg):.1e}° (escala log; "
                 f"critério muito acima)", fontweight="bold")
    _fim(plt, fig, "teste_fkine")


def fig_ikine(D, linhas_texto):
    """D: colunas ok, e_pos_mm, e_ori_deg, iteracoes, tentativas."""
    plt = _plt()
    ok = D[:, 0].astype(bool)
    fig = plt.figure(figsize=(13, 7.5))
    gs = fig.add_gridspec(2, 3)
    a1 = fig.add_subplot(gs[0, 0])
    a1.hist(np.log10(np.maximum(D[ok, 1], 1e-12)), bins=25, color="#1f77b4")
    a1.set_xlabel("log₁₀ erro de posição [mm]")
    a1.set_ylabel("nº de poses")
    a1.set_title("erro de posição (ida e volta)")
    a2 = fig.add_subplot(gs[0, 1])
    a2.hist(np.log10(np.maximum(D[ok, 2], 1e-12)), bins=25, color="#ff7f0e")
    a2.set_xlabel("log₁₀ erro de orientação [°]")
    a2.set_title("erro de orientação")
    a3 = fig.add_subplot(gs[0, 2])
    a3.hist(D[:, 3], bins=30, color="#2ca02c")
    a3.axvline(D[:, 3].mean(), color="k", ls="--", label=f"média {D[:, 3].mean():.1f}")
    a3.set_xlabel("iterações (última semente)")
    a3.set_title("convergência")
    a3.legend()
    for a in (a1, a2, a3):
        a.grid(alpha=0.3)
    at = fig.add_subplot(gs[1, :])
    at.axis("off")
    at.text(0.0, 1.0, "\n".join(linhas_texto), va="top", family="monospace", fontsize=9.5)
    fig.suptitle(f"Parte B — ikine: ida e volta fkine(ikine(T)) ≈ T com N={len(D)} — "
                 f"sucesso {ok.sum()}/{len(D)} ({100 * ok.mean():.1f}%)", fontweight="bold")
    _fim(plt, fig, "teste_ikine")


def fig_jacobiana(L):
    """L: colunas max|J−J_df|, erro relativo, max|J−J_mujoco|."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(L))
    ax.bar(x - 0.2, L[:, 0], 0.4, label="× diferenças finitas (h=1e-6)", color="#1f77b4")
    ax.bar(x + 0.2, np.maximum(L[:, 2], 1e-17), 0.4, label="× MuJoCo mj_jacSite", color="#2ca02c")
    ax.axhline(1e-6, color="r", ls="--", label="tolerância do teste: 1e-6")
    ax.set_yscale("log")
    ax.set_xticks(x, [str(i + 1) for i in x])
    ax.set_xlabel("configuração aleatória")
    ax.set_ylabel("max |J_analítica − J_ref|")
    ax.grid(alpha=0.3, axis="y")
    ax.legend()
    ax.set_title("Parte C.1 — jacobiana geométrica 6×7 (mundo, ponto no TCP) × referências",
                 fontweight="bold")
    _fim(plt, fig, "teste_jacobiana")
