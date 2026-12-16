import argparse

import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from src.limpeza import (
    RAIZ_PROJETO,
    CAMINHO_LIMPO,
    carregar_dados,
    normalizar_texto
)

from src.embeddings import (
    carregar_modelo,
    carregar_embeddings,
    validar_embeddings
)


CAMINHO_RESULTADOS = (
    RAIZ_PROJETO / "resultados" / "resultados_busca.json"
)

TOP_K = 3

CONSULTAS = [
    "déficit fiscal e endividamento do governo",
    "queda da atividade industrial",
    "valorização do dólar e impacto nas exportações",
    "perda do poder de compra das famílias"
]

def gerar_embedding_consulta(
    consulta: str,
    modelo: SentenceTransformer
) -> np.ndarray:
    """Transforma uma consulta em um vetor semântico."""

    consulta = normalizar_texto(consulta)

    if not consulta:
        raise ValueError(
            "A consulta não pode ser vazia."
        )

    entrada = f"query: {consulta}"

    tokens = modelo.tokenizer(
        entrada,
        truncation=False,
        add_special_tokens=True
    )["input_ids"]

    if len(tokens) > modelo.max_seq_length:
        raise ValueError(
            "A consulta excede o limite de tokens do modelo."
        )

    embedding = modelo.encode(
        [entrada],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False
    ).astype(np.float32)

    validar_embeddings(embedding, 1)

    return embedding

def calcular_similaridade(
    embedding_consulta: np.ndarray,
    embeddings_documentos: np.ndarray
) -> np.ndarray:

    scores = cosine_similarity(
        embedding_consulta,
        embeddings_documentos
    ).ravel()

    return scores

def ordenar_resultados(
    df: pd.DataFrame,
    scores: np.ndarray,
    top_k: int = TOP_K
) -> pd.DataFrame:

    if len(df) != len(scores):
        raise ValueError(
            "Quantidade de scores incompatível com a base."
        )

    if not 1 <= top_k <= len(df):
        raise ValueError(
            "Quantidade de resultados inválida."
        )

    posicoes = np.lexsort(
        (df["id"].to_numpy(), -scores)
    )[:top_k]

    resultados = df.iloc[posicoes][
        ["id", "titulo", "texto", "categoria"]
    ].copy().reset_index(drop=True)

    resultados.insert(
        0,
        "posicao",
        range(1, len(resultados) + 1)
    )

    resultados["score"] = scores[posicoes]

    return resultados

def buscar_noticias(
    consulta: str,
    df: pd.DataFrame,
    embeddings: np.ndarray,
    modelo: SentenceTransformer,
    top_k: int = TOP_K
) -> pd.DataFrame:

    embedding_consulta = gerar_embedding_consulta(
        consulta,
        modelo
    )

    scores = calcular_similaridade(
        embedding_consulta,
        embeddings
    )

    resultados = ordenar_resultados(
        df,
        scores,
        top_k
    )

    resultados.insert(
        0,
        "consulta",
        normalizar_texto(consulta)
    )

    return resultados

def exibir_resultados(
    resultados: pd.DataFrame
) -> None:

    consulta = resultados.iloc[0]["consulta"]

    print("\n" + "=" * 70)
    print(f"CONSULTA: {consulta}")
    print("=" * 70)

    for noticia in resultados.itertuples(index=False):

        categoria = (
            noticia.categoria
            if pd.notna(noticia.categoria)
            else "Sem classificação"
        )

        print(f"\n#{noticia.posicao} — ID {noticia.id}")
        print(f"Título: {noticia.titulo}")
        print(f"Categoria: {categoria}")
        print(f"Score: {noticia.score:.4f}")

def executar_busca(
    df: pd.DataFrame | None = None,
    embeddings: np.ndarray | None = None,
    modelo: SentenceTransformer | None = None,
    consulta: str | None = None
) -> pd.DataFrame:

    print("\n" + "=" * 50)
    print("ETAPA 3 — BUSCA SEMÂNTICA")
    print("=" * 50)

    if df is None:
        df = carregar_dados(CAMINHO_LIMPO)

    if embeddings is None:
        embeddings = carregar_embeddings(df)

    if modelo is None:
        modelo = carregar_modelo()

    consultas = (
        CONSULTAS
        if consulta is None
        else [consulta]
    )

    todos_resultados = []

    for query in consultas:

        resultados = buscar_noticias(
            query,
            df,
            embeddings,
            modelo
        )

        exibir_resultados(resultados)

        todos_resultados.append(resultados)

    df_resultados = pd.concat(
        todos_resultados,
        ignore_index=True
    )

    if consulta is None:

        CAMINHO_RESULTADOS.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        df_resultados.to_json(
            CAMINHO_RESULTADOS,
            orient="records",
            force_ascii=False,
            indent=4,
            double_precision=8
        )

        print(f"\nArquivo gerado: {CAMINHO_RESULTADOS}")

    print("\nEtapa 3 concluída com sucesso.")

    return df_resultados

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Motor de busca semântica FGV IBRE"
    )

    parser.add_argument(
        "--consulta",
        type=str,
        help="Consulta personalizada em texto livre."
    )

    args = parser.parse_args()

    executar_busca(
        consulta=args.consulta
    )