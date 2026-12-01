"""Parte B — teste de ida e volta da IK + casos de falha.

1. Sorteia N=200 configurações válidas q_i, calcula T_i = fkine(q_i) e
   verifica fkine(ikine(T_i)) ≈ T_i (sem informar q_i ao solver).
2. Pose inalcançável e pose que exige junta fora do limite: o solver deve
   devolver ok=False com motivo (e ikine_or_raise deve levantar IKError).
3. Múltiplas soluções para a mesma pose (ramos e auto-movimento).

    python testes/teste_ikine.py [--mostrar]  → resumo + figuras/teste_ikine.{csv,png}
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from cinematica.fkine import fkine, rot_error_deg  # noqa: E402
from cinematica.ikine import IKError, ikine, ikine_or_raise, ikine_solucoes  # noqa: E402
from cinematica.jacobiana import jacobiana, manipulabilidade  # noqa: E402
from cinematica.robo import Q_HOME, Q_MAX, Q_MIN  # noqa: E402

N = 200
TEXTO: list[str] = []   # o que é impresso também vai para o painel de texto da figura


def log(msg=""):
    print(msg)
    TEXTO.append(msg)


def ida_e_volta():
    rng = np.random.default_rng(2026)
    dados = []
    t0 = time.perf_counter()
    for _ in range(N):
        q = rng.uniform(Q_MIN, Q_MAX)
        T = fkine(q)
        r = ikine(T)
        T2 = fkine(r.q)
        ep = np.linalg.norm(T2[:3, 3] - T[:3, 3]) * 1000
        eo = rot_error_deg(T2[:3, :3], T[:3, :3])
        dados.append([r.ok, ep, eo, r.iteracoes, r.tentativas])
    dt = time.perf_counter() - t0
    D = np.array(dados, float)
    ok = D[:, 0].astype(bool)
    np.savetxt(ROOT / "figuras" / "teste_ikine.csv", D, delimiter=",",
               header="ok,e_pos_mm,e_ori_deg,iteracoes,tentativas", comments="", fmt="%.6g")
    log(f"Ida e volta (N={N}): sucesso {ok.sum()}/{N} ({100 * ok.mean():.1f}%)")
    log(f"  erro máx: posição {D[ok, 1].max():.2e} mm | orientação {D[ok, 2].max():.2e}°")
    log(f"  iterações: média {D[:, 3].mean():.1f}, máx {D[:, 3].max():.0f} | "
        f"sementes usadas: média {D[:, 4].mean():.2f} | {1000 * dt / N:.0f} ms por IK")
    print("  → figuras/teste_ikine.csv")
    return ok.mean() >= 0.99, D


def casos_de_falha():
    R = np.array([[-1.0, 0, 0], [0, 1.0, 0], [0, 0, -1.0]])
    ok = True
    casos = [
        ("inalcançável (x=1.2 m)", [1.2, 0.0, 0.3], {}),
        # (z=-0.4 m NÃO serve: está a 0.84 m do ombro, dentro do alcance — a IK
        #  não conhece o chão; quem barra isso no app é MIN_TCP_Z em scripts/cell.py)
        ("acima do alcance (z=1.4 m)", [0.0, 0.0, 1.4], {}),
        # Alcançável com os limites reais, mas não se q4 for limitado a [0, 0.5] rad:
        ("limite de junta (q4 ≤ 0.5)", [0.45, 0.0, 0.3],
         {"q_max": np.where(np.arange(7) == 3, 0.5, Q_MAX)}),
    ]
    for nome, p, kw in casos:
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = p
        r = ikine(T, **kw)
        try:
            ikine_or_raise(T, **kw)
            levantou = False
        except IKError:
            levantou = True
        log(f"{nome:28s} → ok={r.ok} | {r.motivo} | IKError: {levantou}")
        ok &= (not r.ok) and levantou
    return ok


def multiplas_solucoes():
    T = fkine(Q_HOME)
    sols = ikine_solucoes(T, n_sementes=40)
    log(f"Múltiplas soluções para a pose de home: {len(sols)} distintas (> 0.5 rad)")
    for s in sols[:6]:
        ramo = "punho normal (q6>0)" if s.q[5] > 0 else "punho invertido (q6<0)"
        w = manipulabilidade(jacobiana(s.q))["w"]
        log(f"  q = {np.array2string(s.q, precision=2, suppress_small=True)}  {ramo:22s} w={w:.4f}")
    log("  Regra de escolha do ikine(): a primeira semente é q0 (posição atual) e o termo de "
        "espaço nulo puxa para q_rest\n  → solução mais próxima da postura atual/repouso.")
    return len(sols) > 1


if __name__ == "__main__":
    (ROOT / "figuras").mkdir(exist_ok=True)
    a, D = ida_e_volta()
    log()
    b = casos_de_falha()
    log()
    c = multiplas_solucoes()
    print()
    from figuras_testes import fig_ikine
    fig_ikine(D, TEXTO)
    print("✅ todos os testes passaram" if (a and b and c) else "❌ algum teste falhou")
    raise SystemExit(0 if (a and b and c) else 1)
