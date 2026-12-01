# Simulação MuJoCo — UFACTORY xArm7

Estação de organização de peças sobre uma bancada com o UFACTORY xArm7 (7 juntas rotacionais + garra), simulada no MuJoCo.

- **Projeto 1:** cenário, pegar/soltar peças com física de contato, IK, rotina fixa.
- **Projeto 2 (ECOM062):** cinemática direta e inversa, jacobiana, singularidades, manipulabilidade e controle de velocidade *resolved-rate* em três cenários.

> **Arquivos do robô:** o modelo oficial xArm7 possui malhas 3D que não vêm neste repositório. Execute `./setup_model.sh`, que baixa a pasta `ufactory_xarm7` do MuJoCo Menagerie (licença BSD-3-Clause). Requer Git e internet uma única vez.

## 1. Instalação

Requisitos: Python 3.10+, Git, ambiente gráfico (para o viewer). Testado com MuJoCo 4.0.0 e 4.0.1.

```bash
git clone https://github.com/Matheus-Melo-dos-Santos/mujoco_xarm7_project
cd mujoco_xarm7_project
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt      # mujoco, numpy, matplotlib
./setup_model.sh                     # Windows: bash setup_model.sh
```

No macOS, se o viewer passivo não abrir, use `mjpython` no lugar de `python`.

## 2. Estrutura

```text
cinematica/      fkine (DH modificado), ikine (DLS), jacobiana, manipulabilidade,
                 controle resolved-rate, singularidades (mapa de w, elipsoides)
cenarios/        cenário 1 (reta), 2 (singularidade, pinv × DLS), 3 (alvo móvel + espaço nulo)
simulacao/       cena MuJoCo (inspection_cell.xml), interface modo velocidade (sim.py), demos no viewer
testes/          FK × simulador, ida e volta da IK, jacobiana × diferenças finitas
figuras/         gráficos (PNG) + dados (CSV) gerados pelos scripts
scripts/         aplicação do Projeto 1 (pegar/soltar, slots, rotina, terminal)
video.py         um comando por etapa do vídeo
IA.md            diário de uso de IA
```

## 3. Como rodar

Tudo a partir da raiz do projeto, com o ambiente ativado.

| Parte | Comando | Saída |
|---|---|---|
| Aplicação (Projeto 1) | `python scripts/main.py` | viewer + rotina; comandos no terminal (`help`) |
| A — FK × simulador | `python testes/teste_fkine.py` | tabela + `figuras/tabela_fkine.csv` + `teste_fkine.png` |
| B — IK ida e volta | `python testes/teste_ikine.py` | resumo + `figuras/teste_ikine.{csv,png}` |
| C.1 — Jacobiana | `python testes/teste_jacobiana.py` | resumo + `figuras/teste_jacobiana.{csv,png}` |
| C.2/C.3 — Singularidades, w, elipsoides | `python cinematica/singularidades.py` | `figuras/mapa_w_*.png`, `figuras/elipsoides.png` |
| D — Cenário 1 | `python cenarios/cenario1_reta.py` | `figuras/cenario1_reta.{png,csv}` |
| D — Cenário 2 | `python cenarios/cenario2_singularidade.py` | `figuras/cenario2_{pinv,dls}.{png,csv}`, `cenario2_pinv_x_dls.png` |
| D — Cenário 3 | `python cenarios/cenario3_alvo_movel.py` | `figuras/cenario3_*.{png,csv}` |
| Tudo de uma vez | `python video.py figuras` | regenera todas as figuras e CSVs (~2 min) |

Nos testes e em `cinematica/singularidades.py`, `--mostrar` abre o gráfico numa janela. Em `singularidades.py`, as figuras já geradas são reaproveitadas; use `--recalcular` para refazê-las (~1 min).

Opções dos cenários:
- `--viewer` roda no MuJoCo em tempo real.
- `--ao-vivo` faz o mesmo e abre ao lado os gráficos de 3 painéis, atualizados durante a simulação.
- `--mostrar` abre as figuras no fim.

O cenário 3 também tem `--interativo`: arraste a esfera vermelha no viewer (duplo clique e depois Ctrl + botão direito) e o robô a segue em modo velocidade.

## 4. Comandos para o vídeo

`python video.py` lista as etapas. `python video.py <etapa>` executa cada uma e **abre a visualização**: janela de gráfico, viewer do MuJoCo ou os dois. Quando há duas janelas em sequência, feche a primeira para abrir a próxima. Correspondência com o roteiro do enunciado:

| Roteiro (critério) | Etapa | O que aparece | Já existia? |
|---|---|---|---|
| Robô e aplicação do Projeto 1 | `robo` | rotina A→B→A pegando peças | sim: `scripts/main.py` |
| V1 — FK validada | `fk` | gráfico dos erros nas 20 configurações → viewer com a esfera verde da fkine sobre o TCP | novo |
| V1 — IK com múltiplas soluções | `ik` | gráfico da ida e volta N=200 + falhas tratadas → viewer com 5 soluções da mesma pose | novo (o `goto X Y Z` do app também usa essa IK) |
| V1 — Jacobiana | `jacobiana` | gráfico do erro × diferenças finitas e × MuJoCo | novo |
| V1 — Singularidade no simulador | `singularidade`, `interna` | cotovelo esticando com o elipsoide achatando; σ_min e direção perdida no terminal | novo |
| V1 — Mapa de w e elipsoides | `manipulabilidade` | mapa w(q4,q6), mapa no plano x-z, 3 elipsoides | novo |
| V2 — Cenário 1 ao lado dos gráficos | `cenario1` | viewer + 3 painéis ao vivo | novo |
| V2 — Cenário 2, pinv × DLS | `cenario2` | pinv, depois DLS, ao vivo + figura comparativa | novo |
| V2 — Cenário 3 | `cenario3` / `jog` | alvo móvel sem/com espaço nulo; jog interativo | novo (o `follow on` do app faz algo parecido, em posição) |
| V3 — Uso de IA | `ia` | imprime o `IA.md` | novo |

## 5. Resultados (resumo)

**Modelagem.** DH modificado (Craig), derivado da cadeia de corpos do MJCF oficial. O TCP é o site `link_tcp` (ponta dos dedos). A jacobiana é geométrica 6×7, no referencial do mundo, com ponto de referência no TCP e linhas [v; ω]. As juntas operam em **modo velocidade**: os atuadores do Menagerie são reconfigurados como `τ = k_v(q̇_ref − q̇)` (`simulacao/sim.py`), com limite de 180°/s (folha de dados) e compensação de gravidade.

| Teste | Resultado |
|---|---|
| A — FK × simulador (20 configs: home, zero, cada junta nos 2 limites, 4 aleatórias) | erro máx **5,6e-13 mm** e **4,2e-6°** ✅ |
| B — IK ida e volta (N=200 aleatórias) | **198/200 (99%)**, erro máx 0,01 mm / 0,006°, 35 iterações em média |
| B — pose inalcançável / limite de junta | `ok=False` + motivo; `ikine_or_raise` levanta `IKError` |
| B — múltiplas soluções (pose de home) | 16 soluções distintas: 2 ramos (q6 > 0 e q6 < 0) × auto-movimento do cotovelo; escolhe a mais próxima da postura atual |
| C.1 — J × diferenças finitas / × `mj_jacSite` | 1,8e-10 / 2,7e-15 ✅ |

**Singularidades (C.2)**

| Tipo | Configuração | Direção perdida |
|---|---|---|
| Fronteira — cotovelo esticado | q4* = π − atan(0,0525/0,293) − atan(0,0775/0,3425) = **2,742 rad**, qualquer valor das demais juntas | translação radial (ombro→punho) com a orientação fixa |
| Interna — eixos 1 e 3 colineares (q2 = 0) com 1, 5 e 7 concorrentes | curva em (q4, q6) com q3 = q5 = 0; ex.: q4 = 1,0, q6 = −0,168 | translação lateral (y) + rotação |

**Cenários (D), medidos no simulador**

| Cenário | ‖e_p‖ máx / RMS | max \|q̇\| | w mín | Observação |
|---|---|---|---|---|
| 1 — reta 0,44 m, trapezoidal 0,1 m/s | 1,7 / 1,3 mm | 13°/s | 0,052 | sem saturação; orientação mantida (erro ≤ 0,13°) |
| 2 — pinv | 11,9 / 3,3 mm | pede **5300 rad/s**, satura 12% do tempo | ≈ 0 | trepidação em e, w e q̇ |
| 2 — DLS (ε = 0,04, λ_max = 0,03) | 16,5 / 3,4 mm | pede 4,8 rad/s, satura 1% | 0,0002 | suave; pico de erro na *saída* da singularidade |
| 3 — alvo móvel, sem espaço nulo | 2,2 / 1,5 mm | 31°/s | 0,021 | w(2 s) = 0,035 |
| 3 — alvo móvel, com ∇w no espaço nulo | 4,9 / 1,7 mm | 28°/s | 0,020 | w(2 s) = **0,058**; os vales de w são impostos pela tarefa |

## 6. Gráficos e dados (`figuras/`)

Todos os gráficos de cenário usam dados **medidos no simulador** (q, q̇, pose e velocidade do TCP). Cada PNG tem um CSV com o mesmo nome e uma coluna por sinal.

| Arquivo | O que mostra |
|---|---|
| `cenario1_reta.png` | 3 painéis: ① q e q̇ (limites tracejados), ② posição e ‖v‖ desejada × medida, erro, ③ w e σ_min; marcas de início, fim da aceleração e frenagem |
| `cenario2_pinv.png`, `cenario2_dls.png` | os mesmos 3 painéis para cada método; faixa laranja = velocidade saturada |
| `cenario2_pinv_x_dls.png` | pinv × DLS nos mesmos eixos: max\|q̇\| pedida/medida (escala log), ‖e‖, w, σ_min, λ |
| `cenario3_{sem,com}_espaco_nulo.png` | 3 painéis do alvo móvel |
| `cenario3_espaco_nulo.png` | w, σ_min e erro sem × com otimização no espaço nulo |
| `mapa_w_q4_q6.png` | w(q4, q6) com as singularidades em vermelho (demais juntas em 0 e em home) |
| `mapa_w_xz_cenario2.png` | w no plano x-z com a garra para baixo + trajetória do cenário 2 sobreposta |
| `elipsoides.png` | elipsoide de velocidade linear (orientação fixa): bem condicionada, intermediária e quase singular |
| `teste_fkine.png` | Parte A: erro de posição e de orientação por configuração (escala log) com os critérios tracejados |
| `teste_ikine.png` | Parte B: histogramas de erro e de iterações da ida e volta, casos de falha e soluções múltiplas |
| `teste_jacobiana.png` | Parte C.1: erro da J × diferenças finitas e × `mj_jacSite` por configuração |
| `tabela_fkine.csv`, `teste_ikine.csv`, `teste_jacobiana.csv` | dados das Partes A, B e C.1 |

**Tratamento de limites no controlador** (`cinematica/controle.py`):
- **Posição:** a componente que empurraria uma junta além do limite (com margem de 0,05 rad) é zerada.
- **Velocidade:** se alguma |q̇_i| passar de 180°/s, o vetor inteiro é escalonado pelo mesmo fator. A direção da ferramenta se mantém, só o movimento fica mais lento.

## 7. Aplicação do Projeto 1 (`scripts/main.py`)

Bancada com duas bandejas: **A** (azul, y > 0) e **B** (verde, y < 0), cada uma com slots 1–3. Há três peças dinâmicas, agarradas só por atrito. A esfera vermelha é um alvo arrastável.

```bash
python scripts/main.py                         # executa a rotina e aceita comandos
python scripts/main.py --no-auto               # só abre o viewer
python scripts/main.py --headless --run routine status
```

| Comando | Ação |
|---|---|
| `goto X Y Z` | leva o TCP até (X, Y, Z) m, garra para baixo (usa `cinematica.ikine`) |
| `target` / `marker X Y Z` / `follow on\|off` | ir até a esfera / mover a esfera / seguir a esfera ao soltá-la |
| `pick S`, `place S`, `move S1 S2`, `swap S1 S2` | pegar, soltar, mover e trocar peças entre slots |
| `routine`, `demo`, `home`, `open`, `close` | rotina A→B→A, demo das juntas, repouso, garra |
| `status`, `stop`, `reset`, `quit` | estado, cancelar, reiniciar, sair |

Coordenadas: origem na base do robô, x para a bancada, z para cima. O tampo das bandejas fica em z = 0,18 m, e o app recusa alvos com z < 0,185 m.

## 8. Uso de IA

Ver [IA.md](IA.md).

## 9. Limitações conhecidas

- A IK não conhece colisões: pontos alcançáveis podem atravessar a bancada ou o chão. O app barra z < 0,185 m, e os cenários usam trajetórias livres de colisão.
- A singularidade interna q = 0 existe na matemática, mas nela a garra entra na bancada. A demo usa outro ponto da mesma curva.
- O servo de velocidade tem atraso. O amortecimento de junta do modelo (até 10 N·m·s/rad) causa ~1–2 mm de erro em regime no cenário 1.
- No MuJoCo 4.0 em Linux/Wayland, sair do viewer passivo com `with` causa *segfault*; por isso os scripts fecham o viewer explicitamente.
- A cena é carregada por caminho absoluto. Com caminho relativo, o MuJoCo 4 resolve errado o `meshdir` do arquivo incluído, e a antiga correção manual do `xarm7.xml` deixou de ser necessária.

## 10. Referências

- Google DeepMind. **MuJoCo Menagerie — UFACTORY xArm7**. <https://github.com/google-deepmind/mujoco_menagerie/tree/main/ufactory_xarm7>
- Google DeepMind. **MuJoCo Python documentation**. <https://mujoco.readthedocs.io/en/stable/python.html>
- Craig, J. J. *Introduction to Robotics* (DH modificado). Lynch & Park, *Modern Robotics*, caps. 4–6. Siciliano et al., *Robotics*, caps. 2–3.
- Nakamura & Hanafusa (1986); Maciejewski & Klein (1988): DLS com amortecimento variável.
