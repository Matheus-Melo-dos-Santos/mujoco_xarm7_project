"""Comandos por etapa do vídeo (roteiro do enunciado, critérios V1–V3).

    python video.py              # lista as etapas
    python video.py <etapa>      # roda a etapa
    python video.py figuras      # regenera TODAS as figuras/CSVs (sem janelas)

Cada etapa só chama os scripts do repositório; nada aqui é exclusivo do vídeo.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable

# etapa: (critério, descrição, [comandos])
ETAPAS = {
    "robo": ("—", "Robô e aplicação do Projeto 1 (rotina de pegar/soltar, IK, slots)",
             [["scripts/main.py"]]),
    "fk": ("V1", "FK validada: gráfico dos erros (20 configs) → feche → esfera da fkine sobre o TCP no viewer",
           [["testes/teste_fkine.py", "--mostrar"], ["simulacao/demos.py", "fk"]]),
    "ik": ("V1", "IK: gráfico da ida e volta N=200 + falhas → feche → várias soluções da mesma pose no viewer",
           [["testes/teste_ikine.py", "--mostrar"], ["simulacao/demos.py", "ik"]]),
    "jacobiana": ("V1", "Jacobiana: gráfico do erro × diferenças finitas e × MuJoCo",
                  [["testes/teste_jacobiana.py", "--mostrar"]]),
    "singularidade": ("V1", "Singularidade de fronteira (cotovelo esticado) no simulador, elipsoide achatando",
                      [["simulacao/demos.py", "singularidade"]]),
    "interna": ("V1", "Singularidade interna (eixos 1 e 3 colineares) no simulador",
                [["simulacao/demos.py", "interna"]]),
    "manipulabilidade": ("V1", "Mapa de w(q4,q6), mapa de w no plano x-z e 3 elipsoides",
                         [["cinematica/singularidades.py", "--mostrar"]]),
    "cenario1": ("V2", "Cenário 1 — reta trapezoidal A→B ao lado dos gráficos ao vivo",
                 [["cenarios/cenario1_reta.py", "--ao-vivo"]]),
    "cenario2": ("V2", "Cenário 2 — singularidade: pseudo-inversa e depois DLS, ao vivo + comparação",
                 [["cenarios/cenario2_singularidade.py", "--ao-vivo", "--mostrar"]]),
    "cenario3": ("V2", "Cenário 3 — alvo móvel sem/com espaço nulo, ao vivo + comparação",
                 [["cenarios/cenario3_alvo_movel.py", "--ao-vivo", "--mostrar"]]),
    "jog": ("V2", "Cenário 3 interativo — arraste a esfera e o robô segue em modo velocidade",
            [["cenarios/cenario3_alvo_movel.py", "--interativo"]]),
    "ia": ("V3", "Mostra o IA.md (episódios de intervenção) no terminal", None),
}

FIGURAS = [
    ["testes/teste_fkine.py"], ["testes/teste_ikine.py"], ["testes/teste_jacobiana.py"],
    ["cenarios/cenario1_reta.py"], ["cenarios/cenario2_singularidade.py"],
    ["cenarios/cenario3_alvo_movel.py"], ["cinematica/singularidades.py"],
]


def rodar(cmd):
    print(f"\n$ python {' '.join(cmd)}")
    r = subprocess.run([PY, *cmd], cwd=ROOT)
    if r.returncode != 0:
        print(f"(saiu com código {r.returncode})")
    return r.returncode


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        print(f"{'etapa':17s} {'crit.':5s} descrição")
        for k, (c, d, _) in ETAPAS.items():
            print(f"{k:17s} {c:5s} {d}")
        print(f"{'figuras':17s} {'—':5s} regenera todas as figuras e CSVs em figuras/ (~2 min)")
        return
    etapa = sys.argv[1]
    if etapa == "figuras":
        falhas = sum(rodar(c) != 0 for c in FIGURAS)
        raise SystemExit(1 if falhas else 0)
    if etapa == "ia":
        print((ROOT / "IA.md").read_text(encoding="utf-8"))
        return
    if etapa not in ETAPAS:
        print(f"Etapa desconhecida: {etapa}. Rode 'python video.py' para listar.")
        raise SystemExit(1)
    for cmd in ETAPAS[etapa][2]:
        rodar(cmd)


if __name__ == "__main__":
    main()
