"""Parte A — validação da fkine (DH modificado) contra o simulador MuJoCo.

20 configurações: home, zero, cada junta no limite inferior e superior
(demais em home) e 4 aleatórias. Compara a pose do site ``link_tcp`` lida no
MuJoCo com fkine(q). Critério: erro de posição < 1 mm e orientação < 0,5°.

    python testes/teste_fkine.py            → tabela + figuras/tabela_fkine.csv + figuras/teste_fkine.png
    python testes/teste_fkine.py --mostrar  → idem e abre o gráfico
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from cinematica.fkine import fkine, rot_error_deg  # noqa: E402
from cinematica.robo import Q_HOME, Q_MAX, Q_MIN  # noqa: E402
from simulacao.sim import Sim  # noqa: E402


def configuracoes():
    cfgs = [("home", Q_HOME.copy()), ("zero", np.zeros(7))]
    for i in range(7):
        for nome, lim in (("mín", Q_MIN[i]), ("máx", Q_MAX[i])):
            q = Q_HOME.copy()
            q[i] = lim
            cfgs.append((f"q{i + 1} {nome}", q))
    rng = np.random.default_rng(42)
    for k in range(4):
        cfgs.append((f"aleatória {k + 1}", rng.uniform(Q_MIN, Q_MAX)))
    return cfgs


def main():
    sim = Sim("posicao")
    m, d = sim.model, sim.data
    linhas, nomes = [], []
    print(f"{'config':14s} | {'q [rad]':52s} | e_pos [mm] | e_ori [°]")
    print("-" * 95)
    for nome, q in configuracoes():
        d.qpos[sim.qadr] = q
        mujoco.mj_kinematics(m, d)
        T_sim = sim.tcp_pose()
        T = fkine(q)
        ep = np.linalg.norm(T[:3, 3] - T_sim[:3, 3]) * 1000
        eo = rot_error_deg(T[:3, :3], T_sim[:3, :3])
        linhas.append([ep, eo, *q, *T[:3, 3], *T_sim[:3, 3]])
        nomes.append(nome)
        print(f"{nome:14s} | {np.array2string(q, precision=2, suppress_small=True):52s} | "
              f"{ep:10.2e} | {eo:9.2e}")
    L = np.array(linhas)
    cab = "e_pos_mm,e_ori_deg," + ",".join(f"q{i}" for i in range(1, 8)) + \
          ",x_calc,y_calc,z_calc,x_sim,y_sim,z_sim"
    (ROOT / "figuras").mkdir(exist_ok=True)
    np.savetxt(ROOT / "figuras" / "tabela_fkine.csv", L, delimiter=",", header=cab, comments="", fmt="%.6g")
    print("-" * 95)
    print(f"máximo: posição {L[:, 0].max():.2e} mm | orientação {L[:, 1].max():.2e}° "
          f"({len(L)} configurações) → figuras/tabela_fkine.csv")
    ok = L[:, 0].max() < 1.0 and L[:, 1].max() < 0.5
    print("✅ critério atendido (< 1 mm, < 0,5°)" if ok else "❌ critério NÃO atendido")
    from figuras_testes import fig_fkine
    fig_fkine(nomes, L[:, 0], L[:, 1])
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
