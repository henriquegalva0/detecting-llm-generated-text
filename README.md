# Classificando Texto Gerado por LLMs

**Detecção supervisionada de autoria humana vs. ChatGPT e generalização entre domínios**
Base metodológica: 10 passos do *Example Deep Learning Project* (Neuromatch Academy).

---

## 1. Resumo do estudo

| Elemento | Definição |
|---|---|
| **Pergunta** | Um classificador distingue respostas humanas de respostas do ChatGPT? O desempenho se mantém em domínios não vistos? |
| **Dataset** | HC3 (Guo et al., 2023), subconjunto em inglês |
| **X** | Texto da resposta (string → tokens) |
| **Y** | 0 = humano · 1 = LLM (classe positiva) |
| **Modelo principal** | DistilBERT com fine-tuning (AdamW) |
| **Comparações** | Dummy · RL com features superficiais · TF-IDF + RL |
| **Métrica primária** | F1-macro no teste, com IC 95% por bootstrap |
| **Métricas de apoio** | Acurácia, precisão, recall, ROC-AUC, FPR, TPR @ FPR = 1% |
| **Protocolos** | **A:** mesmo domínio (split por pergunta) · **B:** domínio não visto (leave-one-domain-out) |
| **Hipóteses** | H1 contexto > n-gramas · H2 atalhos superficiais · H3 queda fora do domínio |

---

## 2. Pergunta e objetivo (Passo 1)

**Por quê?** Textos de LLMs são comuns em trabalhos acadêmicos, fóruns e notícias. Detectar autoria importa (integridade acadêmica, moderação), mas **acusar um humano injustamente tem custo alto**.

**Pergunta de pesquisa:** um classificador supervisionado distingue respostas humanas das do ChatGPT e esse desempenho se mantém em domínios não vistos no treino?

**Objetivos (cada um vira um número):**
- **O1.** Medir F1-macro in-domain do modelo principal e das comparações.
- **O2.** Medir quanto do sinal vem de atalhos superficiais (comprimento, pontuação).
- **O3.** Medir a queda em domínio não visto: **ΔOOD = F1_in − F1_out**.

**Escopo:** piloto, classificação binária, inglês, um único gerador (ChatGPT). Não é um detector de produção; mede o que é possível e onde falha.

---

## 3. Revisão de literatura (Passo 2)

- **HC3 (Guo et al., 2023):** dezenas de milhares de respostas de humanos especialistas e do ChatGPT às mesmas perguntas (domínios abertos, finanças, medicina, direito, psicologia). Traz detectores de referência.
- **Kaggle *LLM – Detect AI Generated Text* (2023–24):** ~10 mil redações; problema tratado como classificação binária supervisionada.
- **Clássicos vs. transformers:** comparam RL, SVM e XGBoost com transformers (Hua & Yao, 2024; Alikhanov et al., 2026).
- **Vazamento e generalização:** Alikhanov et al. usam split por tópico (mesma lógica do split por pergunta aqui). Detectores comerciais falham com textos modificados e autores não nativos.

**Posicionamento:** tema não inédito, aceitável para disciplina. A contribuição é uma **avaliação controlada**: mesma pergunta nas duas classes, baselines e teste fora do domínio.

---

## 4. Dados, X e Y (Passo 3)

### 4.1 Fonte
HC3 em inglês (`Hello-SimpleAI/HC3`, Hugging Face, CC-BY-SA).

| Campo | Tipo | Uso |
|---|---|---|
| `question` | string | ID de grupo para o split (não é feature) |
| `human_answers` | lista | Exemplos com Y = 0 |
| `chatgpt_answers` | lista | Exemplos com Y = 1 |
| `source` | string | Domínio: `reddit_eli5`, `open_qa`, `wiki_csai`, `medicine`, `finance` (usado no protocolo B; não é feature) |

> Conferir nomes exatos de arquivos/domínios na análise exploratória.

### 4.2 Unidade de análise
Uma **resposta** = uma linha `(texto, rótulo, domínio, id_pergunta)`.
Dataset: **D = {(xᵢ, yᵢ)}, i = 1…N**.

- **X** por modelo:
  - DistilBERT: até 256 tokens (`input_ids` + `attention_mask`)
  - TF-IDF + RL: vetor esparso de uni e bigramas
  - RL superficial: 6 features numéricas
- **Y** ∈ {0, 1}
- **Tarefa:** aprender f(x) → P(y=1 | x); prever ŷ = 1 se P ≥ 0,5.

### 4.3 Pré-processamento e controle de qualidade
- **Pareamento por pergunta:** sortear 1 resposta humana + 1 do ChatGPT por pergunta → classes 50/50 e mesmos tópicos (o modelo não acerta só pelo assunto).
- **Limpeza mínima:** remover vazias, duplicadas e muito curtas (< 5 palavras). **Não** remover pontuação nem caixa (fazem parte do sinal).
- **Teto por domínio:** `reddit_eli5` é muito maior → limitar (ex.: 3.000 perguntas).
- **Checagem de artefatos:** procurar marcas que entregam o rótulo (frases-padrão do ChatGPT, espaçamento/pontuação diferentes entre fontes). Registrar → alimenta H2.
- **EDA obrigatória:** N por classe × domínio; histograma de comprimento por classe; 3 exemplos por classe.

---

## 5. Hipóteses (Passo 4)

Definidas **antes** dos experimentos.

| Hipótese | Métrica | Critério de decisão |
|---|---|---|
| **H1.** In-domain, DistilBERT tem F1-macro maior que TF-IDF + RL (capta contexto além de palavras isoladas). | ΔF1 = F1_BERT − F1_TF-IDF | IC 95% (bootstrap) de ΔF1 todo > 0 **e** McNemar p < 0,05 |
| **H2.** Só com features superficiais o modelo supera o acaso, mas fica abaixo dos modelos de conteúdo. | ROC-AUC e F1-macro do M1 | IC 95% da ROC-AUC > 0,5 **e** F1-macro < TF-IDF e < DistilBERT |
| **H3.** Todos pioram fora do domínio; a queda é menor no DistilBERT. | ΔOOD (média dos 5 domínios) | (1) ΔOOD > 0 para todos; (2) ΔOOD_BERT < ΔOOD_TF-IDF em ≥ 4 dos 5 domínios |

**Lógica:** H1 = o modelo complexo vale o custo? · H2 = o resultado é real ou atalho? · H3 = serve fora do laboratório? (H1–H3 ↔ O1–O3)

---

## 6. Modelos (Passo 5)

| ID | Modelo | Representação de X | Papel |
|---|---|---|---|
| **M0** | Dummy (classe estratificada) | nenhuma | Piso do acaso (F1 ≈ 0,5) |
| **M1** | Regressão Logística (L2) | 6 features superficiais, com z-score: nº de caracteres, palavras, frases, tamanho médio de palavra, razão type-token, proporção de pontuação | Testa H2 |
| **M2** | TF-IDF + Regressão Logística (L2) | uni + bigramas, até 50 mil termos, `sublinear_tf`; C ∈ {0,1; 1; 10} escolhido na validação | Baseline clássico forte (H1 e H3) |
| **M3** | DistilBERT (fine-tuning) | tokens WordPiece, até 256 | **Modelo principal** |

**Por que DistilBERT?** Versão comprimida do BERT (~66 M de parâmetros; Sanh et al., 2019). Treina em GPU gratuita (Colab T4) em poucos minutos por época e já traz representações de sintaxe e contexto. Segue a regra: *usar a ferramenta mais simples capaz de responder à pergunta*.

---

## 7. Arquitetura do modelo principal (Passo 6)

```
Texto (X) → Tokenizador WordPiece (máx. 256) → DistilBERT (6 camadas)
          → [CLS] 768-d → dropout 0,1 → Linear 768→2 + softmax
          → P(LLM) → limiar 0,5 → classe 0 ou 1

Perda: entropia cruzada vs. Y
Otimização: AdamW + scheduler linear (warmup); gradientes atualizam todos os pesos
```

---

## 8. Implementação (Passo 7)

### 8.1 Configuração do M3

| Item | Configuração | Por quê |
|---|---|---|
| Arquitetura | `distilbert-base-uncased` + cabeça linear (768→2) | Classificação binária sobre `[CLS]` |
| Entrada | `max_length=256`, truncamento, padding dinâmico | Cobre a maioria das respostas |
| Perda | Entropia cruzada | Penaliza previsões confiantes e erradas |
| Otimizador | AdamW: lr=2×10⁻⁵, β₁=0,9, β₂=0,999, ε=10⁻⁸, weight_decay=0,01 | Passo por parâmetro; decaimento de peso separado do gradiente (Loshchilov & Hutter, 2019); lr pequeno preserva o pré-treino |
| Scheduler | Linear, warmup de 10% dos passos | Evita instabilidade inicial; lr → 0 no fim |
| Batch / épocas | 16 / até 3 | Faixa usual; cabe em 16 GB com fp16 |
| Early stopping | F1-macro na validação, paciência = 1 | Evita overfitting |
| Regularização | Dropout 0,1 + weight decay | Controla a variância |
| Sementes | 3 seeds (42, 43, 44) | Média ± desvio-padrão |
| Limiar | 0,5 (outros limiares via curva ROC/FPR) | Limiar neutro |

**Comparações:** M1 e M2 com scikit-learn (`LogisticRegression`, `max_iter=1000`); M0 com `DummyClassifier(strategy='stratified')`.

### 8.2 Protocolos de divisão

**Protocolo A: in-domain (split por pergunta)**
`treino 70% | validação 15% | teste 15%`

**Protocolo B: out-of-domain (leave-one-domain-out, 5 rodadas)**
Ex. rodada `medicine`: treino + validação = `reddit_eli5`, `open_qa`, `wiki_csai`, `finance`; teste = `medicine` (nunca visto).

- **Split por pergunta** (`GroupShuffleSplit`, grupo = `id_pergunta`): as duas respostas de uma pergunta ficam no mesmo conjunto. Sem isso há **vazamento** (mesmo assunto em treino e teste → resultado otimista).
- **Regra de ouro:** hiperparâmetros (C do TF-IDF, época de parada do BERT) só na validação. **Teste usado uma única vez**, no final.

---

## 9. Checagem de sanidade (Passo 8)

Antes de testar hipóteses:
- [ ] M0 dá F1 ≈ 0,5 (classes balanceadas, métrica correta).
- [ ] Loss de treino do M3 cai; a de validação estabiliza sem divergir.
- [ ] M3 sobreajusta um mini-lote de ~64 exemplos (acurácia de treino ≈ 100%) → tem capacidade e o código está correto.
- [ ] Função reutilizável `avaliar(modelo, treino, teste) → dict de métricas`, igual para todos os modelos e protocolos.

---

## 10. Avaliação (Passo 9)

### 10.1 Matriz de confusão (classe positiva = LLM)

| | Previsto: humano (0) | Previsto: LLM (1) |
|---|---|---|
| **Real: humano (0)** | TN: humano reconhecido | **FP: humano acusado de usar IA** |
| **Real: LLM (1)** | FN: IA passou como humano | TP: IA detectada |

### 10.2 Métricas

| Métrica | Fórmula | Leitura |
|---|---|---|
| **F1-macro** (primária) | média de F1_humano e F1_LLM; F1 = 2PR/(P+R) | Resume as duas classes. Acaso ≈ 0,5; perfeito = 1 |
| Acurácia | (TP+TN)/N | Válida porque o teste é 50/50 |
| Precisão | TP/(TP+FP) | Quando diz "é IA", quanto acerta |
| Recall (TPR) | TP/(TP+FN) | % da IA capturada |
| **FPR** | FP/(FP+TN) | % de humanos acusados injustamente (**erro mais caro**) |
| ROC-AUC | área sob TPR × FPR | P(score de IA > score de humano); independe do limiar |
| TPR @ FPR = 1% | TPR no limiar com FPR = 0,01 | IA detectada tolerando 1 humano acusado a cada 100 |

**Por que F1-macro?** Nenhuma classe esconde os erros da outra (importante no protocolo B, onde o teste pode desbalancear levemente após a limpeza). A FPR é reportada à parte por concentrar o custo social.

### 10.3 Incerteza

| Fonte de variação | Procedimento | Reporta |
|---|---|---|
| Aleatoriedade do treino | M3 com 3 seeds | Média ± desvio-padrão |
| Amostra de teste finita | Bootstrap: 1.000 reamostragens com reposição | IC 95% (percentis 2,5 e 97,5) |
| Comparar 2 modelos no mesmo teste | Teste de McNemar (pareado) | χ² e p-valor |

**McNemar:** só importam os casos de discordância. b = A acerta e B erra; c = A erra e B acerta.
`χ² = (|b − c| − 1)² / (b + c)`, 1 grau de liberdade.

**Exemplo (valores ilustrativos):** teste com 2.000 respostas; b = 60 (BERT acerta, TF-IDF erra), c = 30.
χ² = (|60 − 30| − 1)² / 90 = 841 / 90 ≈ **9,34** → p ≈ 0,002 < 0,05. A vantagem do DistilBERT não é acaso → a favor de H1.

### 10.4 Como ler os resultados (exemplo ilustrativo)
Suponha M3 com F1-macro in-domain = 0,96 [0,95–0,97], FPR = 0,03 e F1-macro OOD médio = 0,84:
- Separa bem as classes in-domain (muito acima do acaso, 0,5).
- FPR = 0,03 → ~30 em cada 1.000 humanos marcados como IA. Pode ser alto demais para avaliar alunos, mesmo com F1 alto.
- ΔOOD = 0,96 − 0,84 = **0,12** → parte do aprendizado é específica do domínio (H3, parte 1).

> Números só ilustram o raciocínio; não são resultados esperados nem medidos.

### 10.5 Análise de erros
- **Por comprimento:** F1 e FPR por quartil. Se o desempenho cai quando humano e LLM têm comprimento parecido, o modelo depende de comprimento (→ H2).
- **Por domínio:** matriz de confusão do M3 em cada domínio do protocolo B.
- **Qualitativa:** ler 10 FP e 10 FN e descrever em tabela (ex.: "humano muito formal", "ChatGPT curto").

### 10.6 Entregáveis (a preencher)

**Tabela R1: Protocolo A (in-domain)**

| Modelo | Acurácia | F1-macro [IC 95%] | ROC-AUC | FPR | TPR@FPR=1% |
|---|---|---|---|---|---|
| M0 Dummy | | | | | |
| M1 RL superficial | | | | | |
| M2 TF-IDF + RL | | | | | |
| M3 DistilBERT (média ± dp) | | | | | |

**Tabela R2: Protocolo B (F1-macro por domínio de teste)**

| Modelo | reddit_eli5 | open_qa | wiki_csai | medicine | finance | Média | ΔOOD |
|---|---|---|---|---|---|---|---|
| M1 | | | | | | | |
| M2 | | | | | | | |
| M3 | | | | | | | |

**Figuras:**
- **F1:** curvas ROC dos 4 modelos (protocolo A)
- **F2:** barras de F1-macro in-domain vs. out-of-domain por modelo
- **F3:** matriz de confusão normalizada do M3
- **F4:** F1 por quartil de comprimento

### 10.7 Hipótese → evidência

| Hipótese | Evidência | Conclusão possível |
|---|---|---|
| H1 | R1 (ΔF1 com IC) + McNemar M3 vs. M2 | Suportada / não suportada / inconclusiva (IC cruza 0) |
| H2 | R1 (linha M1) + F4 | Quanto é resolvido só por estilo superficial |
| H3 | R2 (coluna ΔOOD) + F2 | Se e quanto o detector generaliza; qual modelo generaliza melhor |

---

## 11. Resumo para publicação (Passo 10, formato A–G)

- **(A) Fenômeno:** textos de LLMs são difíceis de distinguir de textos humanos.
- **(B) Pergunta:** um classificador supervisionado distingue respostas humanas das do ChatGPT, e isso generaliza para domínios novos?
- **(C) Hipóteses:** H1 DistilBERT > TF-IDF · H2 features superficiais > acaso · H3 queda fora do domínio, menor no DistilBERT.
- **(D) Método:** HC3 pareado por pergunta; 4 modelos; protocolos in-domain e leave-one-domain-out; F1-macro com IC bootstrap e McNemar.
- **(E) Resultados:** M3 obteve F1-macro = __ [__–__] in-domain e __ fora do domínio (ΔOOD = __); M1 obteve ROC-AUC = __.
- **(F) Conclusão:** H1 __, H2 __, H3 __.
- **(G) Limitações e próximos passos:** abaixo.

### Limitações
- Um único gerador (ChatGPT de 2022–23): não generaliza automaticamente para LLMs atuais.
- Só inglês e formato pergunta-resposta; textos humanos editados por IA (ou o inverso) não são cobertos.
- Rótulo "humano" pode ter ruído (respostas de fórum podem conter texto copiado).

### Próximos passos
- Testar em outro corpus (ex.: redações Kaggle DAIGT) como teste externo.
- Incluir textos parafraseados.

---

## Apêndice: esqueleto de código (carregamento e split)

O script original do HC3 pode falhar em versões novas de `datasets`; alternativa: baixar o JSONL direto.

```python
import json, random, pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.model_selection import GroupShuffleSplit

path = hf_hub_download("Hello-SimpleAI/HC3", "all.jsonl", repo_type="dataset")
rows, rng = [], random.Random(42)
for qid, line in enumerate(open(path, encoding="utf-8")):
    r = json.loads(line)
    hum = [t for t in r["human_answers"] if len(t.split()) >= 5]
    gpt = [t for t in r["chatgpt_answers"] if len(t.split()) >= 5]
    if hum and gpt:  # pareamento 1:1
        rows.append((rng.choice(hum), 0, r["source"], qid))  # Y = 0 humano
        rows.append((rng.choice(gpt), 1, r["source"], qid))  # Y = 1 LLM

df = pd.DataFrame(rows, columns=["text", "label", "domain", "qid"])
X, y, groups = df["text"], df["label"], df["qid"]

# Protocolo A: split por pergunta (70 / 15 / 15)
gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
tr, rest = next(gss.split(X, y, groups))
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
va, te = next(gss2.split(X.iloc[rest], y.iloc[rest], groups.iloc[rest]))
va, te = rest[va], rest[te]

# Protocolo B: leave-one-domain-out
for d in df["domain"].unique():
    train_idx = df.index[df.domain != d]
    test_idx = df.index[df.domain == d]
    ...  # treinar em train_idx (com validação interna), avaliar em test_idx
```

Para o M3: `AutoModelForSequenceClassification(num_labels=2)` + `Trainer` do Hugging Face (padrão já é AdamW com scheduler linear). Definir `lr`, `weight_decay`, `warmup_ratio`, épocas e batch conforme a tabela da seção 8.1.

---

## Referências

- Alikhanov, A. et al. (2026). *AI Generated Text Detection*. arXiv:2601.03812.
- Efron, B. (1979). Bootstrap methods: another look at the jackknife. *Annals of Statistics*, 7(1), 1–26.
- Guo, B. et al. (2023). *How Close is ChatGPT to Human Experts? Comparison Corpus, Evaluation, and Detection*. arXiv:2301.07597. Dataset: huggingface.co/datasets/Hello-SimpleAI/HC3.
- Hua, H.; Yao, C.-J. (2024). Investigating generative AI models and detection techniques. *Frontiers in Artificial Intelligence*. doi:10.3389/frai.2024.1469197.
- Kaggle / Vanderbilt University & The Learning Agency Lab (2023–24). *LLM – Detect AI Generated Text*.
- Loshchilov, I.; Hutter, F. (2019). Decoupled Weight Decay Regularization. ICLR 2019. arXiv:1711.05101.
- McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12(2), 153–157.
- Neuromatch Academy. *Example Deep Learning Project*. deeplearning.neuromatch.io/projects/modelingsteps/Example_Deep_Learning_Project.html.
- Sanh, V. et al. (2019). DistilBERT, a distilled version of BERT. arXiv:1910.01108.
