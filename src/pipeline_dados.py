"""Pipeline de dados do HC3 (inglês) -> dataset pareado humano vs. ChatGPT.

Saídas em data/:
  hc3_pareado.parquet   OFICIAL: (row_id, text, label, domain, qid); label 0 = humano, 1 = ChatGPT
  hc3_pareado.csv       mesma coisa, só para inspeção
  qid_perguntas.parquet uma linha por qid: domínio, pergunta representativa e todas as perguntas
                        brutas agrupadas nele (útil para análise de erros)

Uso (na raiz do projeto):
    uv run python src/pipeline_dados.py

Etapas, nesta ordem (a ordem importa — ver comentários):
    1. Carregar all.jsonl numa revisão fixa do repositório no Hugging Face.
    2. Agrupar linhas com a mesma pergunta (texto normalizado).
    3. Juntar perguntas que compartilham alguma resposta válida (mesmo domínio) -> qid.
    4. Explodir: uma linha por resposta.
    5. Remover respostas vazias, com < 5 palavras, lixo de interface/coleta e eco da pergunta.
    6. Remover respostas duplicadas no dataset inteiro (mantém a 1ª ocorrência).
    7. Parear 1:1 por pergunta (1 humana + 1 ChatGPT).
    8. Teto de 3.000 perguntas no reddit_eli5.
O texto NÃO é alterado (pontuação, caixa e artefatos ficam como estão).

Sorteios: todos os sorteios (pareamento, teto e, em gerar_splits.py, os splits) ordenam os
itens por SHA-256 de (seed, etapa, identificador). Isso dá o mesmo resultado em qualquer versão
de Python/numpy/pandas, ao contrário de geradores aleatórios de bibliotecas.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

SEED = 42
MIN_PALAVRAS = 5
TETO_ELI5 = 3000
DOMINIOS = ["reddit_eli5", "open_qa", "wiki_csai", "medicine", "finance"]

# Revisão fixa do dataset: garante que todos do grupo leiam exatamente o mesmo arquivo,
# mesmo que o repositório no Hugging Face seja atualizado.
HC3_REPO = "Hello-SimpleAI/HC3"
HC3_ARQUIVO = "all.jsonl"
HC3_REVISAO = "4d0ff18143b5a7e1b1e79beb540c04549d1e59d3"

# Respostas que NÃO são respostas do modelo/autor: mensagens de erro, texto da interface do
# site colado junto, página de verificação do Cloudflare, aviso de política de conteúdo e o
# e-mail de quem coletou os dados. Rótulo inválido -> removidas (decisões D2, 2026-11-21 e
# 2026-11-27). Aplicado às duas classes; na prática só a classe ChatGPT é atingida.
MARCADORES_INVALIDOS = [
    "there was an error generating a response",
    "too many requests in 1 hour",
    "network error",
    "authentication token has expired",
    "only one message at a time",
    "regenerate response",
    "clear conversations",
    "openai discord",
    "free research preview",
    "checking if the site connection is secure",  # página do Cloudflare
    "may violate our content policy",             # aviso de política de conteúdo da interface
    "copy code",                                  # botão da interface colado em blocos de código
]
REGEX_INVALIDOS = [
    re.compile(r"^\s*!"),             # "!" da interface colado no início da resposta
    re.compile(r"(?m)^\s*Q\.\s"),     # eco da pergunta do paciente ("Q. ... Hi doctor, ...")
    re.compile(r"[\w.+-]+@163\.com"),   # e-mail de quem coletou os dados (não reproduzido aqui)
]

RAIZ = Path(__file__).resolve().parents[1]
SAIDA = RAIZ / "data"


def configurar_saida() -> None:
    """Evita UnicodeEncodeError no Windows quando a saída é redirecionada (Δ, →, acentos)."""
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass


def ordem_hash(*partes) -> str:
    """Chave de sorteio determinística e independente de versão de biblioteca."""
    return hashlib.sha256("|".join(map(str, (SEED, *partes))).encode("utf-8")).hexdigest()


def normalizar_espacos(t: str) -> str:
    """Colapsa espaços/quebras de linha. Usado só como CHAVE de comparação, nunca no texto salvo."""
    return " ".join(t.split())


def chave_pergunta(t: str) -> str:
    return normalizar_espacos(t).lower()


def eh_invalida(texto: str) -> bool:
    t = texto.lower()
    return any(m in t for m in MARCADORES_INVALIDOS) or any(r.search(texto) for r in REGEX_INVALIDOS)


def eh_eco_da_pergunta(texto: str, perguntas: list[str]) -> bool:
    """A 'resposta' é só a pergunta repetida (ignorando caixa, espaços e pontuação final)."""
    n = lambda s: normalizar_espacos(s).lower().strip(" ?.!")
    return n(texto) in {n(p) for p in perguntas}


def eh_valida(texto: str, perguntas: list[str]) -> bool:
    return (len(texto.split()) >= MIN_PALAVRAS and not eh_invalida(texto)
            and not eh_eco_da_pergunta(texto, perguntas))


def carregar_bruto() -> list[dict]:
    caminho = hf_hub_download(HC3_REPO, HC3_ARQUIVO, repo_type="dataset", revision=HC3_REVISAO)
    with open(caminho, encoding="utf-8") as f:
        return [json.loads(linha) for linha in f]


def agrupar_perguntas(brutas: list[dict]) -> list[dict]:
    """Etapas 2 e 3: define o qid.

    (2) Linhas com a mesma pergunta (minúsculas + espaços colapsados) são unidas: 833 perguntas
        aparecem em duas linhas do arquivo (830 no reddit_eli5, 3 no wiki_csai).
    (3) Perguntas do MESMO domínio que compartilham alguma resposta válida também são unidas
        (componentes conexos). São a mesma pergunta com texto diferente — ex.: o mesmo título do
        ELI5 com corpo diferente, ou artigos equivalentes da Wikipedia. Sem isso, a mesma
        pergunta poderia cair em treino e teste. A restrição ao mesmo domínio evita que uma
        resposta genérica (ex.: uma recusa padrão do ChatGPT) junte domínios diferentes.
    qid = ordem de primeira aparição no arquivo (determinístico).
    """
    grupos: dict[str, dict] = {}
    for r in brutas:
        k = chave_pergunta(r["question"])
        g = grupos.setdefault(k, {"perguntas": [], "source": r["source"], "human": [], "chatgpt": []})
        if g["source"] != r["source"]:
            raise ValueError(f"Mesma pergunta em domínios diferentes: {k[:80]!r}")
        if r["question"] not in g["perguntas"]:
            g["perguntas"].append(r["question"])
        g["human"].extend(r["human_answers"])
        g["chatgpt"].extend(r["chatgpt_answers"])
    lista = list(grupos.values())

    # union-find sobre respostas válidas compartilhadas, dentro do mesmo domínio
    pai = list(range(len(lista)))

    def raiz(i: int) -> int:
        while pai[i] != i:
            pai[i] = pai[pai[i]]
            i = pai[i]
        return i

    dono: dict[tuple[str, str], int] = {}
    for i, g in enumerate(lista):
        for t in g["human"] + g["chatgpt"]:
            if not eh_valida(t, g["perguntas"]):
                continue
            k = (g["source"], normalizar_espacos(t))
            if k in dono:
                a, b = raiz(i), raiz(dono[k])
                pai[max(a, b)] = min(a, b)  # a raiz é sempre o grupo que aparece primeiro
            else:
                dono[k] = i

    comps: dict[int, dict] = {}
    for i, g in enumerate(lista):
        c = comps.setdefault(raiz(i), {"perguntas": [], "source": g["source"], "human": [], "chatgpt": []})
        c["perguntas"].extend(g["perguntas"])
        c["human"].extend(g["human"])
        c["chatgpt"].extend(g["chatgpt"])
    return [dict(c, qid=q) for q, c in enumerate(comps[k] for k in sorted(comps))]


def explodir(perguntas: list[dict]) -> pd.DataFrame:
    linhas = []
    for p in perguntas:
        for t in p["human"]:
            linhas.append((t, 0, p["source"], p["qid"]))
        for t in p["chatgpt"]:
            linhas.append((t, 1, p["source"], p["qid"]))
    return pd.DataFrame(linhas, columns=["text", "label", "domain", "qid"])


def main() -> None:
    configurar_saida()
    funil = []  # (etapa, n_respostas_humanas, n_respostas_chatgpt, n_perguntas)

    def registrar(etapa: str, df: pd.DataFrame) -> None:
        c = df["label"].value_counts()
        funil.append((etapa, int(c.get(0, 0)), int(c.get(1, 0)), df["qid"].nunique()))

    # 1-3. Carregar e definir qid
    brutas = carregar_bruto()
    n_grupos_texto = len({chave_pergunta(r["question"]) for r in brutas})
    perguntas = agrupar_perguntas(brutas)
    print(f"Linhas no all.jsonl: {len(brutas)}")
    print(f"Perguntas distintas (texto normalizado): {n_grupos_texto}")
    print(f"qids após juntar perguntas que compartilham resposta: {len(perguntas)}")
    textos_pergunta = {p["qid"]: p["perguntas"] for p in perguntas}

    # 4. Explodir
    df = explodir(perguntas)
    registrar("1. bruto (explodido)", df)

    # 5a. Vazias e curtas
    df = df[df["text"].map(lambda t: len(t.split())) >= MIN_PALAVRAS]
    registrar(f"2. remove vazias e < {MIN_PALAVRAS} palavras", df)

    # 5b. Lixo de interface/coleta e eco da pergunta
    invalida = df["text"].map(eh_invalida)
    eco = df.apply(lambda r: eh_eco_da_pergunta(r["text"], textos_pergunta[r["qid"]]), axis=1)
    print(f"Respostas com lixo de interface/coleta, por classe: "
          f"{df.loc[invalida, 'label'].value_counts().to_dict()}")
    print(f"Respostas que são eco da pergunta, por classe: "
          f"{df.loc[eco & ~invalida, 'label'].value_counts().to_dict()}")
    removidas = pd.DataFrame({
        "dominio": DOMINIOS,
        "lixo_interface_coleta": [int((invalida & (df["domain"] == d)).sum()) for d in DOMINIOS],
        "eco_da_pergunta": [int((eco & ~invalida & (df["domain"] == d)).sum()) for d in DOMINIOS],
        "humanas_removidas": [int(((invalida | eco) & (df["domain"] == d) & (df["label"] == 0)).sum()) for d in DOMINIOS],
        "respostas_chatgpt": [int(((df["domain"] == d) & (df["label"] == 1)).sum()) for d in DOMINIOS],
    })
    df = df[~(invalida | eco)]
    registrar("3. remove lixo de interface/coleta e eco da pergunta", df)

    # 6. Duplicatas no dataset inteiro.
    # Feito ANTES do pareamento: se fosse depois, um par poderia perder uma das respostas e
    # as classes deixariam de ficar 50/50. Mantém a 1ª ocorrência (ordem: qid crescente e,
    # dentro do qid, humanas antes do ChatGPT). A chave ignora diferenças de espaço, não de caixa.
    chave = df["text"].map(normalizar_espacos)
    if (df.groupby(chave)["label"].nunique() > 1).any():
        raise ValueError("Mesmo texto com rótulos diferentes")
    dup = chave.duplicated(keep="first")
    mesmo_qid = dup & (df["qid"] == df.assign(_k=chave).groupby("_k")["qid"].transform("first"))
    dedup = {"removidas": int(dup.sum()), "repetidas_no_mesmo_qid": int(mesmo_qid.sum()),
             "repetidas_de_outro_qid": int((dup & ~mesmo_qid).sum())}
    df = df[~dup]
    registrar("4. remove duplicatas (global)", df)

    # 7. Pareamento 1:1 por pergunta: uma humana e uma do ChatGPT por qid -> classes 50/50 e
    # mesmos tópicos nas duas classes. Escolha = menor hash de (seed, "par", qid, texto).
    pares = []
    for qid, g in df.groupby("qid", sort=True):
        hum = g.loc[g["label"] == 0, "text"].tolist()
        gpt = g.loc[g["label"] == 1, "text"].tolist()
        if hum and gpt:
            dominio = g["domain"].iat[0]
            pares.append((min(hum, key=lambda t: ordem_hash("par", qid, t)), 0, dominio, qid))
            pares.append((min(gpt, key=lambda t: ordem_hash("par", qid, t)), 1, dominio, qid))
    sem_par = df.groupby("qid")["label"].agg(set)
    descartadas = {"sem_resposta_humana": int((sem_par.map(lambda s: 0 not in s)).sum()),
                   "sem_resposta_chatgpt": int((sem_par.map(lambda s: 1 not in s)).sum())}
    print(f"Perguntas descartadas no pareamento: {descartadas}")
    df = pd.DataFrame(pares, columns=["text", "label", "domain", "qid"])
    registrar("5. pareamento 1:1", df)

    # 8. Teto no reddit_eli5: as TETO_ELI5 perguntas de menor hash (seed, "teto", qid).
    # Aplicado depois do pareamento para ter exatamente TETO_ELI5 perguntas utilizáveis.
    # Vale para os dois protocolos (decisão de 2026-11-21).
    qids_eli5 = df.loc[df["domain"] == "reddit_eli5", "qid"].unique().tolist()
    pareadas = df.drop_duplicates("qid")["domain"].value_counts().reindex(DOMINIOS).astype(int).to_dict()
    if len(qids_eli5) > TETO_ELI5:
        manter = set(sorted(qids_eli5, key=lambda q: ordem_hash("teto", q))[:TETO_ELI5])
        df = df[(df["domain"] != "reddit_eli5") | df["qid"].isin(manter)]
    registrar(f"6. teto de {TETO_ELI5} perguntas no reddit_eli5", df)

    # Identificador estável de linha
    df = df.sort_values(["qid", "label"]).reset_index(drop=True)
    df.insert(0, "row_id", range(len(df)))
    df = df[["row_id", "text", "label", "domain", "qid"]]

    verificar(df, textos_pergunta)

    SAIDA.mkdir(exist_ok=True)
    df.to_parquet(SAIDA / "hc3_pareado.parquet", index=False)
    # CSV só para abrir e ler; utf-8-sig para o Excel reconhecer acentos. Não usar nos modelos.
    df.to_csv(SAIDA / "hc3_pareado.csv", index=False, encoding="utf-8-sig")
    qp = pd.DataFrame([{"qid": p["qid"], "domain": p["source"], "pergunta": p["perguntas"][0],
                        "n_perguntas_agrupadas": len(p["perguntas"]),
                        "perguntas_agrupadas": " ||| ".join(p["perguntas"])}
                       for p in perguntas if p["qid"] in set(df["qid"])])
    qp.to_parquet(SAIDA / "qid_perguntas.parquet", index=False)

    # Contadores do pipeline (fonte dos números citados no relatório)
    dir_rel = RAIZ / "outputs" / "pipeline"
    dir_rel.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(funil, columns=["etapa", "humanas", "chatgpt", "perguntas"]).to_csv(dir_rel / "funil.csv", index=False)
    removidas.to_csv(dir_rel / "removidas_invalidas.csv", index=False)
    multi = [p for p in perguntas if len({chave_pergunta(x) for x in p["perguntas"]}) > 1]
    resumo = {
        "linhas_brutas": len(brutas),
        "linhas_brutas_por_dominio": pd.Series([r["source"] for r in brutas]).value_counts().to_dict(),
        "perguntas_texto_normalizado": n_grupos_texto,
        "linhas_repetidas_por_dominio": (pd.Series([r["source"] for r in brutas]).value_counts()
                                          - pd.Series([g for g in {chave_pergunta(r["question"]): r["source"]
                                                       for r in brutas}.values()]).value_counts()).to_dict(),
        "qids": len(perguntas),
        "perguntas_unidas_por_resposta_compartilhada": n_grupos_texto - len(perguntas),
        "qids_com_mais_de_uma_pergunta_por_dominio": pd.Series([p["source"] for p in multi]).value_counts().to_dict(),
        "duplicatas": dedup,
        "descartadas_no_pareamento": descartadas,
        "perguntas_pareadas_por_dominio": pareadas,
        "impressao_digital": impressao_digital(df),
    }
    (dir_rel / "resumo.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")

    imprimir_relatorio(df, funil)


def verificar(df: pd.DataFrame, textos_pergunta: dict) -> None:
    """Checagens automáticas: falham alto se algo estiver errado."""
    por_q = df.groupby("qid")
    assert (por_q.size() == 2).all(), "toda pergunta deve ter exatamente 2 respostas"
    assert (por_q["label"].sum() == 1).all(), "toda pergunta deve ter 1 humana e 1 ChatGPT"
    assert (por_q["domain"].nunique() == 1).all(), "pergunta com mais de um domínio"
    assert not df["text"].map(normalizar_espacos).duplicated().any(), "texto duplicado"
    assert all(eh_valida(t, textos_pergunta[q]) for t, q in zip(df["text"], df["qid"]))
    assert set(df["domain"]) == set(DOMINIOS), f"domínios inesperados: {set(df['domain'])}"
    assert df["label"].mean() == 0.5
    assert (df.loc[df["domain"] == "reddit_eli5", "qid"].nunique()) <= TETO_ELI5
    print("Verificações: OK")


def impressao_digital(df: pd.DataFrame) -> str:
    """Hash do conteúdo (independe da versão do pyarrow). Todos do grupo devem obter o mesmo."""
    h = hashlib.sha256()
    for r in df[["row_id", "label", "domain", "qid", "text"]].itertuples(index=False):
        h.update(f"{r.row_id}\x1f{r.label}\x1f{r.domain}\x1f{r.qid}\x1f{r.text}\x1e".encode("utf-8"))
    return h.hexdigest()[:16]


def imprimir_relatorio(df: pd.DataFrame, funil: list) -> None:
    print("\n== Funil de limpeza (respostas) ==")
    f = pd.DataFrame(funil, columns=["etapa", "humanas", "chatgpt", "perguntas"])
    print(f.to_string(index=False))

    print("\n== N por classe x domínio (dataset final) ==")
    tab = pd.crosstab(df["domain"], df["label"].map({0: "humano", 1: "chatgpt"}), margins=True,
                      margins_name="total")
    print(tab.reindex(DOMINIOS + ["total"]).to_string())

    print(f"\nTotal: {len(df)} respostas, {df['qid'].nunique()} perguntas")
    print(f"Impressão digital do dataset: {impressao_digital(df)}")
    print(f"Arquivos salvos em: {SAIDA}")


if __name__ == "__main__":
    main()
