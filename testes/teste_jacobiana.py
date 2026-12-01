"""Parte C.1 — jacobiana geométrica × diferenças finitas (e × MuJoCo).

Referencial do mundo, ponto de referência no TCP, 6×7 com linhas [v; ω].
Compara em 20 configurações aleatórias:
  - J analítica (z_i × (p − o_i); z_i)  ×  diferenças finitas centrais da fkine
  - J analítica  ×  mj_jacSite do MuJoCo no site link_tcp

    python testes/teste_jacobiana.py [--mostrar]  → resumo + figuras/teste_jacobiana.{csv,png}
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from cinematica.jacobiana import jacobiana, jacobiana_numerica  # noqa: E402
from cinematica.robo import Q_MAX, Q_MIN  # noqa: E402
from simulacao.sim import Sim  # noqa: E402


def main():
    sim = Sim("posicao")
    m, d = sim.model, sim.data
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    rng = np.random.default_rng(7)
    L = []
    for _ in range(20):
        q = rng.uniform(Q_MIN, Q_MAX)
        J = jacobiana(q)
        Jn = jacobiana_numerica(q)
        d.qpos[sim.qadr] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_jacSite(m, d, jacp, jacr, sim.tcp)
        Jm = np.vstack([jacp[:, sim.dadr], jacr[:, sim.dadr]])
        L.append([np.abs(J - Jn).max(), np.linalg.norm(J - Jn) / np.linalg.norm(J),
                  np.abs(J - Jm).max()])
    L = np.array(L)
    np.savetxt(ROOT / "figuras" / "teste_jacobiana.csv", L, delimiter=",",
               header="max_abs_J_menos_Jdf,erro_rel_frobenius,max_abs_J_menos_Jmujoco", comments="", fmt="%.6g")
    print("Jacobiana geométrica 6×7 (mundo, ponto no TCP), 20 configurações aleatórias:")
    print(f"  × diferenças finitas (h=1e-6): erro máx {L[:, 0].max():.2e}, relativo máx {L[:, 1].max():.2e}")
    print(f"  × MuJoCo mj_jacSite:           erro máx {L[:, 2].max():.2e}")
    print("  → figuras/teste_jacobiana.csv")
    ok = L[:, 0].max() < 1e-6 and L[:, 2].max() < 1e-6
    print("✅ jacobiana confere" if ok else "❌ divergência na jacobiana")
    from figuras_testes import fig_jacobiana
    fig_jacobiana(L)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
