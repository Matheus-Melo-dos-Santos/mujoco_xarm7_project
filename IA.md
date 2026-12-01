# Diário de IA

Ferramentas usadas:

| Ferramenta | Onde |
|---|---|
| ChatGPT (OpenAI) | Projeto 1: scripts iniciais e escolha do modelo |
| Claude Code (Anthropic, modelo Claude Sonnet 5.5), no VS Code | Projeto 1 (IK, garra, slots, rotina) e Projeto 2 (cinemática, cenários, figuras, este diário) |

Cada episódio segue os campos do enunciado. Na coluna **"Detectado por"**:
- **aluno** = o erro só foi resolvido com análise minha;
- **teste** = um teste ou número gerado pelo próprio fluxo acusou o erro.

> ⚠️ Os episódios 3 a 10 foram registrados durante a sessão com o Claude Code. Antes de entregar, confira cada um (os comandos de "Como reproduzir" servem para isso), complete a coluna **Intervenção** com a sua análise e marque quais você mesmo identificou. O enunciado pede **≥ 3 episódios de intervenção do aluno**.

---

## Episódio 1 — Limites de junta inválidos (ChatGPT, Projeto 1)

| Campo | Registro |
|---|---|
| Ferramenta / modelo | ChatGPT |
| Objetivo | Gerar o script de demonstração das juntas do xArm7 |
| Pedido (resumo) | "Gere um script MuJoCo que mova cada junta do xArm7 e depois faça um movimento coordenado entre duas áreas" |
| O que veio | Script com poses fixas e amplitudes de movimento por junta |
| Estava correto? | Parcialmente |
| Como verificaram | Rodando no viewer: o braço colidia com a bancada e consigo mesmo |
| Intervenção | Ajuste manual das faixas de movimento por junta (35–45% da faixa) e das poses A/B para eliminar as colisões (commit `8956107`) |
| Detectado por | aluno |

## Episódio 2 — "IK" que só mexia nas juntas (ChatGPT, Projeto 1)

| Campo | Registro |
|---|---|
| Ferramenta / modelo | ChatGPT |
| Objetivo | Posicionar a ponta da garra num ponto (x, y, z) do espaço |
| Pedido (resumo) | "Faça o robô levar o efetuador até a posição X do espaço" |
| O que veio | Ajustes em ângulos de junta, sem resolver f(x, y, z) → (q1…q7) |
| Estava correto? | Não |
| Como verificaram | O TCP não chegava ao ponto pedido no viewer |
| Intervenção | Identifiquei que faltava a cinemática inversa e registrei no README como limitação. Depois ela foi implementada (episódios 4 e 5) |
| Detectado por | aluno |

## Episódio 3 — Caixa de destino fora do alcance (Claude Code, Projeto 1)

| Campo | Registro |
|---|---|
| Ferramenta / modelo | Claude Code (Claude Sonnet 5.5) |
| Objetivo | Adicionar pegar/soltar peças entre as áreas A e B |
| Pedido (resumo) | "Adicione a cinemática inversa, a física de pegar caixas, trocar itens de um slot para o outro e a seleção de uma posição do espaço" |
| O que veio | A IA notou que a caixa de destino original (centro a 0,75 m da base, borda mais distante a ~0,87 m) ficava em boa parte fora do alcance com a garra para baixo (~0,6–0,7 m) e moveu as bandejas para x = 0,42 m |
| Estava correto? | Sim, mas mudou o cenário do Projeto 1 por conta própria |
| Como verificaram | IK falhando para os slots da bandeja B; distância calculada |
| Intervenção | *(preencher: aceitei a mudança? conferi o alcance real do xArm7, 0,7 m, na folha de dados?)* |
| Detectado por | IA |
| Como reproduzir | `git show 8956107:scene/inspection_cell.xml \| grep destination_box` → centro em x = 0,58 + 0,14 = 0,72 m, y = −0,19 m |

## Episódio 4 — IK travando perto da solução: espaço nulo × amortecimento

| Campo | Registro |
|---|---|
| Ferramenta / modelo | Claude Code |
| Objetivo | IK numérica DLS com redundância (espaço nulo puxando para o repouso) |
| Pedido (resumo) | Mesmo do episódio 3 e, no Projeto 2, "ikine com teste de ida e volta N ≥ 100" |
| O que veio | DLS com λ = 0,02 e termo de espaço nulo sempre ativo |
| Estava correto? | Parcialmente: só **253/405** pontos de uma grade convergiram. No Projeto 2, a ida e volta deu **84/100** |
| Como verificaram | As falhas tinham erro de ~2e-5 m, logo acima da tolerância: o solver "parava" perto da solução. Com o DLS, o projetor (I − J⁺J) não é exato, e o puxão para a postura briga com o erro |
| Intervenção | λ = 0,005; o termo de espaço nulo só atua longe da convergência (erro > 1 mm). Resultado: **200/200** e depois 198/200 com sementes novas |
| Detectado por | teste |
| Como reproduzir | Em `cinematica/ikine.py`, remova o `if ep > 1e-3 ...` antes do termo de espaço nulo e rode `python testes/teste_ikine.py` |

## Episódio 5 — Alcance máximo errado e falsas soluções em ±π

| Campo | Registro |
|---|---|
| Ferramenta / modelo | Claude Code |
| Objetivo | Tratar pose inalcançável e listar múltiplas soluções |
| O que veio | (a) Diagnóstico com "alcance ~0,70 m", que é o alcance até o **punho**; o TCP chega a 0,929 m do ombro. Poses válidas eram rotuladas "inalcançáveis". (b) Juntas contínuas cortadas em ±180° criavam soluções "repetidas" presas em ±π |
| Estava correto? | Não |
| Como verificaram | Poses geradas por `fkine` (portanto alcançáveis) recebiam o motivo "inalcançável: 0,92 m"; das "16 soluções", várias eram iguais a menos de 2π |
| Intervenção | Alcance calculado: 0,649 + √(0,076² + 0,269²) = 0,929 m. A IK passou a resolver com os limites reais (±360°) e a escolher o equivalente ±2π mais próximo (`wrap_near`) |
| Detectado por | teste |

## Episódio 6 — Caso de teste errado: "abaixo da base" é alcançável

| Campo | Registro |
|---|---|
| Ferramenta / modelo | Claude Code |
| Objetivo | Testar que a IK recusa pose inalcançável |
| O que veio | Caso de teste "abaixo da base (z = −0,4 m)" esperando `ok=False` |
| Estava correto? | Não: o teste falhou porque a IK **encontrou** solução. O ponto está a 0,84 m do ombro (< 0,929 m). Ele só é impossível por causa do chão, que a IK não conhece |
| Como verificaram | O teste acusou `ok=True`; conferido com a conta da distância |
| Intervenção | Troca por z = 1,4 m (1,01 m do ombro) e comentário no teste explicando que a colisão é barrada por `MIN_TCP_Z` no app, não pela IK |
| Detectado por | teste |
| Como reproduzir | `python -c "import numpy as np; from cinematica import ikine; T=np.diag([-1,1,-1,1.]); T[:3,3]=[0.3,0,-0.4]; print(ikine(T).ok)"` → `True` |

## Episódio 7 — Elipsoide que não achatava na singularidade

| Campo | Registro |
|---|---|
| Ferramenta / modelo | Claude Code |
| Objetivo | Elipsoide de manipulabilidade em 3 configurações (C.3) |
| O que veio | Elipsoide de **J_v** (3×7). Perto do cotovelo esticado (σ_min = 0,004) os semi-eixos ainda eram (0,98; 0,74; **0,21**), sem achatar |
| Estava correto? | Parcialmente: a conta estava certa, mas não mostrava a singularidade. A direção perdida é combinada, v = (−0,45; 0; −0,86) com ω = (0; −0,25; 0): o punho com offset ainda move o TCP radialmente, **girando a ferramenta** |
| Como verificaram | Comparando a figura com σ_min e o vetor singular de saída |
| Intervenção | Elipsoide de velocidade linear **com orientação fixa** (J_v restrita ao núcleo de J_ω), que é o relevante com a garra para baixo. Semi-eixo mínimo: 0,142 → 0,051 → **0,004** |
| Detectado por | IA, ao inspecionar a figura |
| Como reproduzir | `elipsoide_velocidade(J, orientacao_fixa=False)` em `cinematica/jacobiana.py` |

## Episódio 8 — Singularidade interna q = 0 inatingível + diagnóstico errado

| Campo | Registro |
|---|---|
| Ferramenta / modelo | Claude Code |
| Objetivo | Mostrar uma singularidade interna no simulador |
| O que veio | Demo levando o braço para q = 0 (σ_min = 2e-16 na teoria). No simulador, σ_min parou em **0,07**. A IA disse primeiro que era "autocolisão do braço" |
| Estava correto? | Não: a checagem de contatos mostrou que em q = 0 a **garra entra na bancada** (TCP em z ≈ 0,07 m) |
| Como verificaram | Listando `data.contact` no MuJoCo para q = 0 |
| Intervenção | Escolhido outro ponto da mesma curva singular, livre de colisão: q4 = 1,0, q6 = −0,168. No simulador, σ_min = 0,0026 |
| Detectado por | teste (demo no simulador) |

## Episódio 9 — Espaço nulo "sem efeito" no cenário 3

| Campo | Registro |
|---|---|
| Ferramenta / modelo | Claude Code |
| Objetivo | Usar a redundância para maximizar w enquanto segue o alvo |
| O que veio | q̇₀ = k₀∇w com k₀ = 2. As curvas de w com e sem espaço nulo saíram **iguais** |
| Estava correto? | Não, e havia duas causas: (1) a projeção de ∇w no espaço nulo é pequena (~0,03), então k₀ = 2 levaria ~30 s; (2) nos vales de w, w é **plano ao longo do auto-movimento** (∇w·n ≈ 1e-4), ou seja, o mínimo é imposto pela tarefa |
| Como verificaram | Subida de gradiente só cinemática: w vai de 0,025 a 0,073 em ~200 passos |
| Intervenção | k₀ = 25 e postura inicial ruim (a solução de IK de menor w). Agora w(2 s) = 0,058 contra 0,035. Os vales continuam iguais, o que foi registrado como achado |
| Detectado por | teste (figura comparativa) |

## Episódio 10 — DLS também tem pico na saída da singularidade

| Campo | Registro |
|---|---|
| Ferramenta / modelo | Claude Code |
| Objetivo | Comparar pinv × DLS (cenário 2) |
| O que veio | O DLS evita a explosão da pinv (pede 4,8 rad/s contra 5300 rad/s), mas tem um pico de erro de 15–20 mm e ~3 rad/s ao **sair** da singularidade |
| Estava correto? | Comportamento real, não é bug. Varrendo λ_max ∈ {0,02; 0,03; 0,05} e ε ∈ {0,03; 0,04; 0,06}, o pico continua |
| Interpretação | Com o cotovelo totalmente esticado, recuar exige "escolher" o lado de dobra (bifurcação), que a jacobiana não enxerga em 1ª ordem |
| Intervenção | *(preencher: concorda com a explicação? testaria limitar a ida a x < x_lim?)* |
| Detectado por | teste |

---

## O que a IA sozinha não conseguiu fazer

- **Ver o viewer.** O Claude Code só validou o comportamento numericamente: testes, contatos e gráficos em PNG. Ele não viu a janela do MuJoCo. Arrastar a esfera (Ctrl + botão direito), o desenho do elipsoide no viewer e a janela de gráficos ao vivo precisam de conferência visual minha.
- **Saber o que o professor quer ver.** Por exemplo, qual singularidade mostrar no vídeo e se o cenário 3 está ligado à aplicação.
- **Perceber erros de premissa sem rodar.** Os episódios 6 e 8 só apareceram executando; o raciocínio "de cabeça" da IA estava errado.
- **ChatGPT (Projeto 1):** não resolveu a IK nem respeitou colisões (episódios 1 e 2).

## Modelo para novos episódios

| Campo | Registro |
|---|---|
| Ferramenta / modelo | |
| Objetivo | |
| Pedido (resumo) | |
| O que veio | |
| Estava correto? | sim / parcialmente / não |
| Como verificaram | |
| Intervenção | |
| Detectado por | aluno / teste / IA |
| Evidência | trecho, *diff*, gráfico antes/depois |
