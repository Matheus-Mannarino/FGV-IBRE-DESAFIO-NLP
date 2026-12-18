import numpy as np
import pytest

from src.limpeza import (
    carregar_dados,
    limpar_noticias,
    remover_duplicatas
)

from src.embeddings import (
    preparar_documentos,
    validar_embeddings
)

from src.busca_semantica import (
    calcular_similaridade,
    ordenar_resultados
)

from src.classificacao import (
    separar_noticias,
    avaliar_modelos,
    gerar_previsoes,
    validar_previsoes
)


@pytest.fixture(scope="module")
def df_limpo():

    df = carregar_dados()

    return remover_duplicatas(
        limpar_noticias(df)
    )


def test_preparacao_documentos(df_limpo):

    documentos = preparar_documentos(df_limpo)

    assert len(documentos) == 61

    assert all(
        documento.startswith("passage: ")
        for documento in documentos
    )


def test_embeddings_validos():

    embeddings = np.eye(
        3, 384,
        dtype=np.float32
    )

    validar_embeddings(embeddings, 3)


@pytest.mark.parametrize(
    "embeddings",
    [
        np.zeros((3, 100)),
        np.full((3, 384), np.nan),
        np.zeros((3, 384))
    ]
)
def test_embeddings_invalidos(embeddings):

    with pytest.raises(ValueError):

        validar_embeddings(embeddings, 3)


def test_similaridade_cosseno():

    consulta = np.array([[1.0, 0.0]])

    documentos = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0]
    ])

    scores = calcular_similaridade(
        consulta,
        documentos
    )

    assert np.allclose(
        scores,
        [1.0, 0.0, -1.0]
    )


def test_ordenacao_busca(df_limpo):

    df = df_limpo.iloc[:4].copy()

    scores = np.array([
        0.5, 0.9, 0.9, 0.1
    ])

    resultados = ordenar_resultados(
        df,
        scores,
        top_k=3
    )

    ids_esperados = [
        df.iloc[1]["id"],
        df.iloc[2]["id"],
        df.iloc[0]["id"]
    ]

    assert len(resultados) == 3

    assert resultados["id"].tolist() == ids_esperados

    assert resultados["posicao"].tolist() == [1, 2, 3]


def test_separacao_noticias(df_limpo):

    rotuladas, sem_categoria = separar_noticias(df_limpo)

    assert len(rotuladas) == 48

    assert len(sem_categoria) == 13

    assert rotuladas["categoria"].notna().all()

    assert sem_categoria["categoria"].isna().all()

    assert set(rotuladas["id"]).isdisjoint(
        set(sem_categoria["id"])
    )


def test_avaliacao_classificacao(df_limpo):

    rotuladas, _ = separar_noticias(df_limpo)

    metricas, previsoes = avaliar_modelos(rotuladas)

    assert len(metricas) == 8

    assert len(previsoes) == 96

    assert metricas["accuracy"].between(0, 1).all()

    assert metricas["f1_macro"].between(0, 1).all()

    ids_esperados = set(rotuladas["id"])

    for _, grupo in previsoes.groupby("modelo"):

        assert len(grupo) == 48

        assert grupo["id"].is_unique

        assert set(grupo["id"]) == ids_esperados


def test_previsoes_classificacao(df_limpo):

    rotuladas, sem_categoria = separar_noticias(df_limpo)

    previsoes = gerar_previsoes(
        rotuladas,
        sem_categoria
    )

    validar_previsoes(
        previsoes,
        sem_categoria,
        rotuladas
    )

    assert len(previsoes) == 13

    assert previsoes.columns.tolist() == [
        "id",
        "categoria_prevista"
    ]

    assert sem_categoria["categoria"].isna().all()