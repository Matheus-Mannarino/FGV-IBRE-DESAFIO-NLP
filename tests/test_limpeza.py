import json

import pandas as pd
import pytest

from src.limpeza import (
    carregar_dados,
    limpar_texto,
    limpar_noticias,
    remover_duplicatas,
    validar_dados,
    salvar_dados
)


@pytest.mark.parametrize(
    "entrada, esperado",
    [
        (
            "<p>Inflação sobe em outubro.</p>",
            "Inflação sobe em outubro."
        ),
        (
            "Produ&ccedil;&atilde;o industrial",
            "Produção industrial"
        ),
        (
            "Banco    Central \n mantém a Selic.",
            "Banco Central mantém a Selic."
        ),
        (
            "<script>alert('teste');</script><p>PIB.</p>",
            "PIB."
        ),
        (
            "<!-- publicidade --><p>IPCA.</p>",
            "IPCA."
        ),
        (
            '<div class="rodape">Publicidade</div>'
            "<p>Economia.</p>",
            "Economia."
        ),
        (
            "<p>Por Redação | 10 de junho de 2024</p>"
            "<p>Inflação recua.</p>",
            "Inflação recua."
        ),
        (
            "<p>04/06/2024</p><p>PIB cresce.</p>",
            "PIB cresce."
        ),
        (
            "<p>PIB cresce.</p>"
            "<p>Leia também: Dólar sobe.</p>",
            "PIB cresce."
        ),
        (
            '<p>Segundo o <a href="https://exemplo.com">'
            "IBGE</a>, o PIB cresceu.</p>",
            "Segundo o IBGE, o PIB cresceu."
        ),
        (
            "<p>R$&nbsp;745 bilhões e 6,2% do PIB.</p>",
            "R$ 745 bilhões e 6,2% do PIB."
        ),
        (
            "<p>Os gastos com publicidade aumentaram.</p>",
            "Os gastos com publicidade aumentaram."
        ),
        (
            "  <p>Dólar.</p>  ",
            "Dólar."
        )
    ]
)
def test_limpar_texto(entrada, esperado):
    assert limpar_texto(entrada) == esperado


def test_entrada_invalida():
    with pytest.raises(TypeError):
        limpar_texto(None)


def test_idempotencia():
    texto = "<p>A inflação&nbsp;subiu 0,5%.</p>"

    resultado = limpar_texto(texto)

    assert limpar_texto(resultado) == resultado


def test_deduplicacao():
    df = carregar_dados()

    resultado = remover_duplicatas(
        limpar_noticias(df)
    )

    assert len(resultado) == 61
    assert not resultado["texto"].duplicated().any()

    ids = set(resultado["id"])

    assert 9 in ids
    assert 55 in ids
    assert 32 not in ids
    assert 52 not in ids


def test_preservacao_nao_rotulados():
    df = carregar_dados()

    resultado = remover_duplicatas(
        limpar_noticias(df)
    )

    ids_originais = set(
        df.loc[df["categoria"].isna(), "id"]
    )

    ids_finais = set(
        resultado.loc[resultado["categoria"].isna(), "id"]
    )

    assert ids_originais == ids_finais
    assert len(ids_finais) == 13
    assert 47 in ids_finais


def test_integridade_base():
    df = carregar_dados()

    resultado = remover_duplicatas(
        limpar_noticias(df)
    )

    validar_dados(df, resultado)

    assert resultado["id"].is_unique
    assert resultado["categoria"].notna().sum() == 48

    assert (
        resultado["categoria"]
        .value_counts()
        .eq(8)
        .all()
    )


def test_exportacao_json(tmp_path):
    df = carregar_dados()

    resultado = remover_duplicatas(
        limpar_noticias(df)
    )

    caminho = tmp_path / "noticias_limpas.json"

    salvar_dados(resultado, caminho)

    with open(caminho, encoding="utf-8") as arquivo:
        dados = json.load(arquivo)

    assert len(dados) == 61

    assert sum(
        noticia["categoria"] is None
        for noticia in dados
    ) == 13