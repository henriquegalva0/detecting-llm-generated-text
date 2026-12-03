# Dataset limpo e splits oficiais (v0.2)

Dataset HC3 (inglês) limpo e pareado por pergunta, e os splits dos protocolos A e B que **todos os
modelos do grupo devem usar**.

| | Impressão digital |
|---|---|
| Dataset (`data/hc3_pareado.parquet`) | `9506e6b991092e66` |
| Splits (`splits/splits.parquet`) | `04d98d10612a30a2` |

Os dois valores estão fixados em `src/referencia.py`. Se os arquivos em disco forem diferentes,
`carregar_com_splits()` falha, para ninguém usar sem perceber dados ou splits diferentes dos do grupo.

## Arquivos

```
data/
  hc3_pareado.parquet   DATASET OFICIAL (20.056 respostas, 10.028 perguntas)
  hc3_pareado.csv       o mesmo conteúdo em CSV, só para abrir e ler
splits/
  splits.parquet        SPLITS OFICIAIS (uma coluna por esquema)
  splits.csv            o mesmo conteúdo em CSV
  info.json             seed, proporções e impressões digitais
src/
  gerar_splits.py       gera os splits e define carregar_com_splits()
  pipeline_dados.py     gera o dataset a partir do HC3 bruto (usado aqui só pelas constantes)
  referencia.py         impressões digitais oficiais
```

## Como carregar

Use `carregar_com_splits()`. Ela junta dataset e splits e **confere as impressões digitais**.
Precisa de `pandas`, `pyarrow` e `huggingface_hub` (o `pipeline_dados.py` importa esse último).
Rode a partir da raiz do repositório.

```python
import sys; sys.path.insert(0, "src")
from gerar_splits import carregar_com_splits

df = carregar_com_splits()

# Protocolo A (in-domain)
treino, val, teste = (df[df["A"] == s] for s in ("train", "val", "test"))

# Protocolo B: uma rodada por domínio de teste
for d in ["reddit_eli5", "open_qa", "wiki_csai", "medicine", "finance"]:
    treino_b, val_b, teste_b = (df[df[f"B_{d}"] == s] for s in ("train", "val", "test"))
```

Sem o código, dá para ler direto (só `pandas` e `pyarrow`), mas aí nada é conferido:

```python
import pandas as pd
df = pd.read_parquet("data/hc3_pareado.parquet").merge(
    pd.read_parquet("splits/splits.parquet"), on="row_id", validate="1:1")
```

## Colunas

| Coluna | Significado |
|---|---|
| `row_id` | identificador da resposta (0 … 20.055); chave para juntar dataset, splits e previsões |
| `text` | texto da resposta **exatamente como no HC3** (pontuação, caixa e artefatos preservados) |
| `label` | 0 = humano, 1 = ChatGPT (classe positiva) |
| `domain` | `reddit_eli5`, `open_qa`, `wiki_csai`, `medicine` ou `finance` |
| `qid` | identificador da pergunta; as 2 respostas de um `qid` (1 humana + 1 ChatGPT) estão sempre no mesmo conjunto |
| `A` | protocolo A: `train` 70% / `val` 15% / `test` 15%, sorteio por pergunta, estratificado por domínio |
| `B_<domínio>` | protocolo B: o domínio inteiro é `test`; os outros 4 são `train` 85% / `val` 15%, por pergunta |

Todo conjunto de todo esquema está **exatamente 50/50** entre as classes.

## Licença dos dados

Derivado do HC3 (Guo et al., 2023; `Hello-SimpleAI/HC3` no Hugging Face), distribuído sob
**CC-BY-SA**. Este dataset derivado segue a mesma licença: cite o HC3 e mantenha CC-BY-SA ao
redistribuir.
