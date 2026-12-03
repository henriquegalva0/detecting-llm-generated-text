"""Gera os splits dos protocolos A e B num arquivo único usado pelo grupo inteiro.

Entrada: data/hc3_pareado.parquet (gerado por src/pipeline_dados.py)
Saída:   splits/splits.parquet (oficial), splits/splits.csv (inspeção), splits/info.json

Formato: uma linha por resposta (row_id) e uma coluna por esquema, com valores
"train" / "val" / "test":
    A                 protocolo A (in-domain), 70/15/15 por pergunta
    B_<domínio>       protocolo B (leave-one-domain-out): <domínio> = test;
                      os outros 4 domínios divididos 85/15 (train/val) por pergunta

Decisões (docs/relatorio_parte_pedro.md, D10-D12):
  - Sorteio por PERGUNTA (qid): as duas respostas de uma pergunta ficam sempre juntas.
  - Estratificado por domínio: cada domínio recebe as mesmas proporções (diferença de no
    máximo 1 pergunta pelo arredondamento).
  - Ordem de sorteio = SHA-256 de (seed 42, esquema, qid): mesmo resultado em qualquer versão
    de Python/numpy/pandas. Não usa GroupShuffleSplit.

Uso no código dos modelos:
    from gerar_splits import carregar_com_splits
    df = carregar_com_splits()     # confere dataset e splits contra as impressões digitais oficiais
    treino = df[df["A"] == "train"]

Uso: uv run python src/gerar_splits.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_dados import (DOMINIOS, SAIDA, SEED, configurar_saida,  # noqa: E402
                            impressao_digital, ordem_hash)
from referencia import IMPRESSAO_DATASET, IMPRESSAO_SPLITS  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
DIR_SPLITS = RAIZ / "splits"
PROP_A = {"train": 0.70, "val": 0.15}  # test = resto (0.15)
PROP_VAL_B = 0.15
ESQUEMAS = ["A"] + [f"B_{d}" for d in DOMINIOS]


def sortear_qids(qids, esquema: str) -> list:
    """Ordena os qids pelo hash de (seed, esquema, qid): um 'embaralhamento' reprodutível."""
    return sorted(qids, key=lambda q: ordem_hash("split", esquema, int(q)))


def split_A(df: pd.DataFrame) -> pd.Series:
    """70/15/15 por pergunta, dentro de cada domínio."""
    atrib: dict[int, str] = {}
    for d in DOMINIOS:
        q = sortear_qids(df.loc[df["domain"] == d, "qid"].unique(), "A")
        n_tr = round(PROP_A["train"] * len(q))
        n_va = round(PROP_A["val"] * len(q))
        atrib.update({i: "train" for i in q[:n_tr]})
        atrib.update({i: "val" for i in q[n_tr:n_tr + n_va]})
        atrib.update({i: "test" for i in q[n_tr + n_va:]})
    return df["qid"].map(atrib)


def split_B(df: pd.DataFrame, dominio_teste: str) -> pd.Series:
    """Domínio de teste inteiro = test; nos outros 4, 85/15 train/val por pergunta e por domínio."""
    atrib: dict[int, str] = {}
    for d in DOMINIOS:
        q = df.loc[df["domain"] == d, "qid"].unique()
        if d == dominio_teste:
            atrib.update({int(i): "test" for i in q})
            continue
        q = sortear_qids(q, f"B_{dominio_teste}")
        n_va = round(PROP_VAL_B * len(q))
        atrib.update({i: "val" for i in q[:n_va]})
        atrib.update({i: "train" for i in q[n_va:]})
    return df["qid"].map(atrib)


def impressao_splits(sp: pd.DataFrame) -> str:
    """Hash do conteúdo dos splits (row_id + atribuição em cada esquema)."""
    h = hashlib.sha256()
    for r in sp[["row_id"] + ESQUEMAS].sort_values("row_id").itertuples(index=False):
        h.update(("\x1f".join(map(str, r)) + "\x1e").encode("utf-8"))
    return h.hexdigest()[:16]


def verificar(df: pd.DataFrame, sp: pd.DataFrame) -> None:
    """Checagens automáticas. Falham alto se algo estiver errado."""
    x = df[["row_id", "qid", "label", "domain"]].merge(sp, on="row_id", validate="1:1")
    assert len(x) == len(df) == len(sp)
    for e in ESQUEMAS:
        assert x[e].isin(["train", "val", "test"]).all(), f"{e}: linha sem atribuição"
        # requisito central: nenhum qid em dois conjuntos
        assert (x.groupby("qid")[e].nunique() == 1).all(), f"{e}: qid em mais de um conjunto"
        # pareamento preservado -> todo conjunto 50/50
        for conj, g in x.groupby(e):
            assert g["label"].mean() == 0.5, f"{e}/{conj}: classes desbalanceadas"
        assert set(x[e]) == {"train", "val", "test"}, f"{e}: conjunto vazio"
    for d in DOMINIOS:
        e = f"B_{d}"
        assert (x.loc[x[e] == "test", "domain"] == d).all(), f"{e}: outro domínio no teste"
        assert (x.loc[x["domain"] == d, e] == "test").all(), f"{e}: {d} vazou para train/val"
    print("Verificações: OK")


def imprimir_tabelas(df: pd.DataFrame, sp: pd.DataFrame) -> None:
    x = df[["row_id", "domain"]].merge(sp, on="row_id")
    ordem = ["train", "val", "test"]
    print("\n== Protocolo A: N de respostas por domínio x conjunto ==")
    t = pd.crosstab(x["domain"], x["A"]).reindex(index=DOMINIOS, columns=ordem)
    t.loc["total"] = t.sum()
    pct = t.div(t.sum(axis=1), axis=0).apply(lambda c: c.map(lambda v: f"{v:.1%}"))
    print(t.astype(str).add(" (").add(pct).add(")").to_string())

    print("\n== Protocolo B: N de respostas por rodada ==")
    linhas = []
    for d in DOMINIOS:
        c = x[f"B_{d}"].value_counts()
        linhas.append({"rodada (teste)": d, "train": c["train"], "val": c["val"], "test": c["test"],
                       "val/(train+val)": f"{c['val'] / (c['train'] + c['val']):.1%}"})
    print(pd.DataFrame(linhas).to_string(index=False))

    print("\n== Linhas do teste A por domínio (usadas no ΔOOD pareado) ==")
    print(x.loc[x["A"] == "test", "domain"].value_counts().reindex(DOMINIOS).to_string())


def carregar_com_splits(checar_referencia: bool = True) -> pd.DataFrame:
    """Dataset + colunas de split.

    Falha se (a) os splits não forem deste dataset ou (b) dataset ou splits diferirem das
    impressões digitais oficiais em src/referencia.py — protege contra regerar com outra
    versão/código e seguir usando arquivos diferentes dos do grupo.
    """
    df = pd.read_parquet(SAIDA / "hc3_pareado.parquet")
    sp = pd.read_parquet(DIR_SPLITS / "splits.parquet")
    info = json.loads((DIR_SPLITS / "info.json").read_text(encoding="utf-8"))
    dig_d, dig_s = impressao_digital(df), impressao_splits(sp)
    if dig_d != info["impressao_digital_dataset"]:
        raise ValueError(f"Splits gerados para o dataset {info['impressao_digital_dataset']}, "
                         f"mas o dataset carregado é {dig_d}.")
    if checar_referencia and (dig_d, dig_s) != (IMPRESSAO_DATASET, IMPRESSAO_SPLITS):
        raise ValueError(f"Dataset/splits ({dig_d}/{dig_s}) diferem dos oficiais "
                         f"({IMPRESSAO_DATASET}/{IMPRESSAO_SPLITS}). Use os arquivos do pacote.")
    return df.merge(sp, on="row_id", validate="1:1")


def main() -> None:
    configurar_saida()
    df = pd.read_parquet(SAIDA / "hc3_pareado.parquet")
    sp = pd.DataFrame({"row_id": df["row_id"]})
    sp["A"] = split_A(df)
    for d in DOMINIOS:
        sp[f"B_{d}"] = split_B(df, d)

    verificar(df, sp)

    DIR_SPLITS.mkdir(exist_ok=True)
    sp.to_parquet(DIR_SPLITS / "splits.parquet", index=False)
    sp.to_csv(DIR_SPLITS / "splits.csv", index=False)
    info = {
        "impressao_digital_dataset": impressao_digital(df),
        "impressao_digital_splits": impressao_splits(sp),
        "seed": SEED,
        "protocolo_A": {"train": 0.70, "val": 0.15, "test": 0.15},
        "protocolo_B_val": PROP_VAL_B,
        "estratificado_por": "domain",
        "unidade_de_sorteio": "qid",
        "ordem_de_sorteio": "sha256(seed|split|esquema|qid)",
        "esquemas": ESQUEMAS,
    }
    (DIR_SPLITS / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False),
                                          encoding="utf-8")

    imprimir_tabelas(df, sp)
    ok = (info["impressao_digital_dataset"], info["impressao_digital_splits"]) == \
        (IMPRESSAO_DATASET, IMPRESSAO_SPLITS)
    print(f"\nDataset: {info['impressao_digital_dataset']} | Splits: {info['impressao_digital_splits']}"
          f" | {'IGUAIS aos oficiais' if ok else 'DIFERENTES dos oficiais (src/referencia.py)'}")
    print(f"Salvos em {DIR_SPLITS}")


if __name__ == "__main__":
    main()
