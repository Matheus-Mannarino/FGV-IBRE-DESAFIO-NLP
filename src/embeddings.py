import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer

from src.limpeza import (
    RAIZ_PROJETO,
    CAMINHO_LIMPO,
    carregar_dados
)


NOME_MODELO = "intfloat/multilingual-e5-small"

DIMENSAO_EMBEDDINGS = 384

CAMINHO_EMBEDDINGS = (
    RAIZ_PROJETO / "resultados" / "embeddings.npz"
)

def carregar_modelo() -> SentenceTransformer:
    modelo = SentenceTransformer(
        NOME_MODELO,
        device="cpu"
    )

    return modelo

def preparar_documentos(
    df: pd.DataFrame
) -> list[str]:

    documentos = [
        f"passage: {noticia.titulo}\n{noticia.texto}"
        for noticia in df.itertuples(index=False)
    ]

    return documentos

def verificar_tokens(
    documentos: list[str],
    modelo: SentenceTransformer
) -> dict:
    tokenizacao = modelo.tokenizer(
        documentos,
        truncation=False,
        padding=False,
        add_special_tokens=True
    )

    quantidades = np.array([
        len(tokens)
        for tokens in tokenizacao["input_ids"]
    ])

    limite = modelo.max_seq_length

    estatisticas = {
        "minimo": int(quantidades.min()),
        "maximo": int(quantidades.max()),
        "media": float(quantidades.mean()),
        "limite": limite,
        "acima_limite": int(
            (quantidades > limite).sum()
        )
    }

    return estatisticas

def gerar_embeddings(
    documentos: list[str],
    modelo: SentenceTransformer
) -> np.ndarray:
    embeddings = modelo.encode(
        documentos,
        batch_size=16,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings.astype(np.float32)

def validar_embeddings(
    embeddings: np.ndarray,
    total_documentos: int
) -> None:
    formato_esperado = (
        total_documentos,
        DIMENSAO_EMBEDDINGS
    )

    if embeddings.shape != formato_esperado:
        raise ValueError(
            f"Formato inesperado: {embeddings.shape}. "
            f"Esperado: {formato_esperado}."
        )

    if not np.isfinite(embeddings).all():
        raise ValueError(
            "Foram encontrados valores NaN ou infinitos."
        )

    normas = np.linalg.norm(
        embeddings,
        axis=1
    )

    if not np.allclose(normas, 1.0, atol=1e-5):
        raise ValueError(
            "Os embeddings não estão normalizados."
        )

def salvar_embeddings(
    embeddings: np.ndarray,
    ids: np.ndarray
) -> None:
    if len(embeddings) != len(ids):
        raise ValueError(
            "A quantidade de vetores e IDs é diferente."
        )

    CAMINHO_EMBEDDINGS.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    np.savez_compressed(
        CAMINHO_EMBEDDINGS,
        embeddings=embeddings,
        ids=ids,
        modelo=NOME_MODELO
    )

def executar_embeddings(
    df: pd.DataFrame | None = None,
    modelo: SentenceTransformer | None = None
) -> np.ndarray:
    print("\n" + "=" * 50)
    print("ETAPA 2 — GERAÇÃO DE EMBEDDINGS")
    print("=" * 50)

    if df is None:
        df = carregar_dados(CAMINHO_LIMPO)

    if modelo is None:
        modelo = carregar_modelo()

    documentos = preparar_documentos(df)

    estatisticas = verificar_tokens(
        documentos,
        modelo
    )

    print(f"Modelo: {NOME_MODELO}")
    print(f"Documentos: {len(documentos)}")

    print("\nEstatísticas de tokenização:")

    print(f"Mínimo: {estatisticas['minimo']}")
    print(f"Máximo: {estatisticas['maximo']}")
    print(f"Média: {estatisticas['media']:.2f}")
    print(f"Limite: {estatisticas['limite']}")

    print(
        f"Documentos acima do limite: "
        f"{estatisticas['acima_limite']}"
    )

    if estatisticas["acima_limite"] > 0:
        raise ValueError(
            "Existem documentos que excedem o limite "
            "de tokens do modelo."
        )

    embeddings = gerar_embeddings(
        documentos,
        modelo
    )

    validar_embeddings(
        embeddings,
        len(documentos)
    )

    salvar_embeddings(
        embeddings,
        df["id"].to_numpy(dtype=np.int64)
    )

    print("\nResultados da geração:")

    print(f"Formato da matriz: {embeddings.shape}")
    print(f"Tipo dos dados: {embeddings.dtype}")

    print(
        f"Tamanho da matriz: "
        f"{embeddings.nbytes / 1024:.2f} KiB"
    )

    print(f"\nArquivo gerado: {CAMINHO_EMBEDDINGS}")
    print("Etapa 2 concluída com sucesso.")

    return embeddings

def carregar_embeddings(
    df: pd.DataFrame
) -> np.ndarray:

    with np.load(
        CAMINHO_EMBEDDINGS,
        allow_pickle=False
    ) as arquivo:

        embeddings = arquivo["embeddings"]
        ids = arquivo["ids"]
        modelo = arquivo["modelo"].item()

    if modelo != NOME_MODELO:
        raise ValueError(
            "Os embeddings foram gerados por outro modelo."
        )

    if not np.array_equal(
        ids,
        df["id"].to_numpy()
    ):
        raise ValueError(
            "Os IDs dos embeddings não correspondem "
            "aos IDs da base de notícias."
        )

    validar_embeddings(
        embeddings,
        len(df)
    )

    return embeddings

if __name__ == "__main__":
    executar_embeddings()