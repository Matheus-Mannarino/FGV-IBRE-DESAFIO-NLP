import json
import re
import unicodedata
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup, Comment


RAIZ_PROJETO = Path(__file__).resolve().parent.parent

CAMINHO_BRUTO = (
    RAIZ_PROJETO / "dados" / "noticias_brutas.json"
)

CAMINHO_LIMPO = (
    RAIZ_PROJETO / "dados" / "noticias_limpas.json"
)


PADROES_METADADOS = [
    r"^por\s+redação\b.*$",
    r"^publicado\s+em\b.*$",
    r"^atualizado\s+em\b.*$",
    r"^fonte\s*:.*$",
    r"^leia\s+também\s*:.*$",
    r"^compartilhe\s*:.*$",
    r"^todos\s+os\s+direitos\s+reservados.*$",
    r"^receba\s+as\s+notícias.*$",
    r"^assine\s+a\s+newsletter.*$",
    r"^publicidade[.!]?$",
    r"^\d{2}/\d{2}/\d{4}$",
    r"^\d{2}/\d{2}/\d{4}\s*[-–—]\s*nota\s+à\s+imprensa$",
    r"^\d{2}/\d{2}/\d{4}\s*[-–—]\s*\d{2}h\d{2}\s*\|\s*economia$",
    r"^\[\d{2}/\d{2}/\d{4}\s+\d{2}:\d{2}\]$",
]

PADROES_COMPILADOS = [
    re.compile(padrao, re.IGNORECASE)
    for padrao in PADROES_METADADOS
]

def carregar_dados(
    caminho: Path = CAMINHO_BRUTO
) -> pd.DataFrame:
    """Carrega a base JSON em um DataFrame."""

    with open(caminho, "r", encoding="utf-8") as arquivo:
        dados = json.load(arquivo)

    return pd.DataFrame(dados)

def remover_elementos_html(texto: str) -> str:
    """Remove elementos HTML preservando o conteúdo textual."""

    soup = BeautifulSoup(texto, "html.parser")

    seletores = (
        "script, style, noscript, "
        ".rodape, .data-publicacao"
    )

    for elemento in soup.select(seletores):
        elemento.decompose()

    for comentario in soup.find_all(
        string=lambda elemento: isinstance(elemento, Comment)
    ):
        comentario.extract()

    for elemento in soup.find_all(["p", "div", "br"]):

        if elemento.name == "br":
            elemento.replace_with("\n")

        else:
            elemento.insert_before("\n")
            elemento.insert_after("\n")

    return soup.get_text()

def remover_metadados(texto: str) -> str:
    """Remove blocos editoriais e metadados incorporados."""

    linhas_validas = []

    for linha in texto.splitlines():

        linha = re.sub(r"\s+", " ", linha).strip()

        if not linha:
            continue

        eh_metadado = any(
            padrao.fullmatch(linha)
            for padrao in PADROES_COMPILADOS
        )

        if not eh_metadado:
            linhas_validas.append(linha)

    texto_tratado = " ".join(linhas_validas)

    texto_tratado = re.sub(
        r"https?://\S+",
        "",
        texto_tratado,
        flags=re.IGNORECASE
    )

    return texto_tratado

def normalizar_texto(texto: str) -> str:
    """Normaliza caracteres Unicode e espaços em branco."""

    texto = unicodedata.normalize("NFC", texto)

    texto = texto.replace("\u00a0", " ")

    texto = texto.replace("\u200b", "")
    texto = texto.replace("\ufeff", "")

    texto = re.sub(r"\s+", " ", texto)

    return texto.strip()

def limpar_texto(texto: str) -> str:
    """Executa o pipeline completo de limpeza textual."""

    if not isinstance(texto, str):
        raise TypeError("O conteúdo da notícia deve ser textual.")

    texto = remover_elementos_html(texto)

    texto = remover_metadados(texto)

    texto = normalizar_texto(texto)

    return texto

def limpar_noticias(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica o tratamento textual à base de notícias."""

    df_limpo = df.copy()

    df_limpo["titulo"] = df_limpo["titulo"].map(
        normalizar_texto
    )

    df_limpo["texto"] = df_limpo["texto"].map(
        limpar_texto
    )

    return df_limpo

def remover_duplicatas(df: pd.DataFrame) -> pd.DataFrame:
    """Remove notícias replicadas, priorizando a fonte original."""

    df_tratado = df.copy()

    grupos_duplicados = df_tratado[
        df_tratado.duplicated(subset=["texto"], keep=False)
    ]

    for _, grupo in grupos_duplicados.groupby("texto"):

        if grupo["categoria"].isna().any():
            raise ValueError(
                "Duplicata envolvendo notícia sem categoria. "
                "Necessária revisão manual."
            )

        for coluna in ["titulo", "categoria", "data"]:
            if grupo[coluna].nunique(dropna=False) > 1:
                raise ValueError(
                    f"Duplicatas com divergência em {coluna}."
                )

    df_tratado["eh_replicada"] = (
        df_tratado["fonte"]
        .str.startswith("Replicado de", na=False)
    )

    df_tratado = df_tratado.sort_values(
        ["eh_replicada", "id"]
    )

    df_tratado = df_tratado.drop_duplicates(
        subset=["texto"],
        keep="first"
    )

    df_tratado = df_tratado.drop(
        columns=["eh_replicada"]
    )

    return df_tratado.sort_values("id").reset_index(drop=True)

def validar_dados(
    df_original: pd.DataFrame,
    df_tratado: pd.DataFrame
) -> None:
    """Valida a integridade da base após o tratamento."""

    if not df_tratado["id"].is_unique:
        raise ValueError("Foram encontrados IDs duplicados.")

    if df_tratado["texto"].isna().any():
        raise ValueError("Foram encontrados textos nulos.")

    if df_tratado["texto"].str.strip().eq("").any():
        raise ValueError("Foram encontrados textos vazios.")

    if df_tratado["texto"].duplicated().any():
        raise ValueError("Ainda existem textos duplicados.")

    if df_tratado["texto"].str.contains(
        r"</?[a-zA-Z][^>]*>"
    ).any():
        raise ValueError("Ainda existem elementos HTML.")

    if df_tratado["texto"].str.contains(r"\s{2,}").any():
        raise ValueError("Ainda existem espaços consecutivos.")

    ids_sem_categoria_original = set(
        df_original.loc[
            df_original["categoria"].isna(), "id"
        ]
    )

    ids_sem_categoria_tratado = set(
        df_tratado.loc[
            df_tratado["categoria"].isna(), "id"
        ]
    )

    if ids_sem_categoria_original != ids_sem_categoria_tratado:
        raise ValueError(
            "As notícias sem categoria foram alteradas."
        )

    if list(df_original.columns) != list(df_tratado.columns):
        raise ValueError("A estrutura da base foi alterada.")

    colunas_preservadas = ["categoria", "data", "fonte"]

    original = df_original.set_index("id")
    tratado = df_tratado.set_index("id")

    if not tratado.index.isin(original.index).all():
        raise ValueError("Foram encontrados IDs desconhecidos.")

    if not original.loc[
        tratado.index, colunas_preservadas
    ].equals(tratado[colunas_preservadas]):
        raise ValueError("Os metadados originais foram alterados.")

def salvar_dados(
    df: pd.DataFrame,
    caminho: Path = CAMINHO_LIMPO
) -> None:
    """Exporta os dados tratados para um arquivo JSON."""

    caminho.parent.mkdir(parents=True, exist_ok=True)

    df.to_json(
        caminho,
        orient="records",
        force_ascii=False,
        indent=4
    )

def executar_limpeza() -> pd.DataFrame:
    """Executa a Etapa 1 do desafio de ponta a ponta."""

    df_original = carregar_dados()

    df_limpo = limpar_noticias(df_original)

    df_tratado = remover_duplicatas(df_limpo)

    validar_dados(df_original, df_tratado)

    salvar_dados(df_tratado)

    print("=" * 50)
    print("ETAPA 1 — LIMPEZA E TRATAMENTO")
    print("=" * 50)

    print(f"Registros originais: {len(df_original)}")
    print(f"Registros tratados: {len(df_tratado)}")

    print(
        f"Duplicatas removidas: "
        f"{len(df_original) - len(df_tratado)}"
    )

    print(
        f"Notícias rotuladas: "
        f"{df_tratado['categoria'].notna().sum()}"
    )

    print(
        f"Notícias sem categoria: "
        f"{df_tratado['categoria'].isna().sum()}"
    )

    print(f"\nArquivo gerado: {CAMINHO_LIMPO}")
    print("Etapa 1 concluída com sucesso.")

    return df_tratado


if __name__ == "__main__":
    executar_limpeza()