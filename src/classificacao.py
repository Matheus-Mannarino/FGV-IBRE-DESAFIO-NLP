import argparse

import pandas as pd

from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

from src.limpeza import (
    RAIZ_PROJETO,
    CAMINHO_LIMPO,
    carregar_dados
)


CAMINHO_PREVISOES = (
    RAIZ_PROJETO / "resultados" / "previsoes.csv"
)

RANDOM_STATE = 42
N_FOLDS = 4


def separar_noticias(df: pd.DataFrame):

    """Separa notícias rotuladas e não rotuladas."""

    df_rotuladas = (
        df[df["categoria"].notna()]
        .copy()
        .reset_index(drop=True)
    )

    df_sem_categoria = (
        df[df["categoria"].isna()]
        .copy()
        .reset_index(drop=True)
    )

    return df_rotuladas, df_sem_categoria


def preparar_textos(df: pd.DataFrame) -> pd.Series:

    """Combina título e conteúdo textual das notícias."""

    return (
        df["titulo"] + " " + df["texto"]
    ).str.strip()


def criar_pipeline(classificador=None) -> Pipeline:

    """Cria um pipeline de vetorização e classificação."""

    if classificador is None:

        classificador = LinearSVC(
            C=1.0,
            random_state=RANDOM_STATE,
            max_iter=5000
        )

    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 1),
                strip_accents=None
            )
        ),
        (
            "classificador",
            classificador
        )
    ])


def avaliar_modelos(df_rotuladas: pd.DataFrame):

    """Avalia os modelos por validação cruzada estratificada."""

    X = preparar_textos(df_rotuladas)
    y = df_rotuladas["categoria"]

    cv = StratifiedKFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    folds = list(cv.split(X, y))

    modelos = {
        "DummyClassifier": criar_pipeline(
            DummyClassifier(
                strategy="most_frequent"
            )
        ),
        "LinearSVC": criar_pipeline()
    }

    metricas = []
    previsoes_oof = []

    for nome, pipeline in modelos.items():

        for fold, (idx_treino, idx_validacao) in enumerate(
            folds,
            start=1
        ):

            X_treino = X.iloc[idx_treino]
            X_validacao = X.iloc[idx_validacao]

            y_treino = y.iloc[idx_treino]
            y_validacao = y.iloc[idx_validacao]

            modelo = clone(pipeline)

            modelo.fit(X_treino, y_treino)

            y_pred = modelo.predict(X_validacao)

            metricas.append({
                "modelo": nome,
                "fold": fold,

                "accuracy": accuracy_score(
                    y_validacao, y_pred
                ),

                "precision_macro": precision_score(
                    y_validacao,
                    y_pred,
                    average="macro",
                    zero_division=0
                ),

                "recall_macro": recall_score(
                    y_validacao,
                    y_pred,
                    average="macro",
                    zero_division=0
                ),

                "f1_macro": f1_score(
                    y_validacao,
                    y_pred,
                    average="macro",
                    zero_division=0
                )
            })

            resultados_fold = pd.DataFrame({
                "modelo": nome,
                "fold": fold,

                "id": df_rotuladas.iloc[
                    idx_validacao
                ]["id"].to_numpy(),

                "titulo": df_rotuladas.iloc[
                    idx_validacao
                ]["titulo"].to_numpy(),

                "categoria_real": y_validacao.to_numpy(),

                "categoria_prevista": y_pred
            })

            previsoes_oof.append(resultados_fold)

    df_metricas = pd.DataFrame(metricas)

    df_oof = pd.concat(
        previsoes_oof,
        ignore_index=True
    )

    return df_metricas, df_oof


def exibir_avaliacao(
    df_metricas: pd.DataFrame,
    df_oof: pd.DataFrame
) -> None:

    """Exibe métricas e relatório de classificação."""

    colunas_metricas = [
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro"
    ]

    print("\nMétricas por fold:\n")

    print(
        df_metricas.round(4).to_string(index=False)
    )

    medias = (
        df_metricas.groupby("modelo")[colunas_metricas]
        .mean()
    )

    desvios = (
        df_metricas.groupby("modelo")[colunas_metricas]
        .std()
    )

    print("\nMédias das métricas:\n")
    print(medias.round(4).to_string())

    print("\nDesvios-padrão:\n")
    print(desvios.round(4).to_string())

    df_svc = df_oof[
        df_oof["modelo"] == "LinearSVC"
    ]

    print("\nRelatório de classificação — LinearSVC:\n")

    print(
        classification_report(
            df_svc["categoria_real"],
            df_svc["categoria_prevista"],
            digits=4,
            zero_division=0
        )
    )


def gerar_previsoes(
    df_rotuladas: pd.DataFrame,
    df_sem_categoria: pd.DataFrame
) -> pd.DataFrame:

    """Treina o modelo final e prevê categorias ausentes."""

    X_treino = preparar_textos(df_rotuladas)
    y_treino = df_rotuladas["categoria"]

    X_previsao = preparar_textos(df_sem_categoria)

    modelo = criar_pipeline()

    modelo.fit(X_treino, y_treino)

    categorias_previstas = modelo.predict(X_previsao)

    df_previsoes = pd.DataFrame({
        "id": df_sem_categoria["id"].to_numpy(),
        "categoria_prevista": categorias_previstas
    })

    return df_previsoes


def validar_previsoes(
    df_previsoes: pd.DataFrame,
    df_sem_categoria: pd.DataFrame,
    df_rotuladas: pd.DataFrame
) -> None:

    """Valida a integridade das previsões geradas."""

    if not df_previsoes["id"].is_unique:

        raise ValueError("IDs duplicados nas previsões.")

    if set(df_previsoes["id"]) != set(df_sem_categoria["id"]):

        raise ValueError("IDs das previsões incompatíveis.")

    if df_previsoes["categoria_prevista"].isna().any():

        raise ValueError("Foram encontradas previsões nulas.")

    categorias_validas = set(df_rotuladas["categoria"])

    if not df_previsoes["categoria_prevista"].isin(
        categorias_validas
    ).all():

        raise ValueError("Categorias previstas inválidas.")


def executar_classificacao(
    df=None,
    somente_avaliar=False
):

    print("=" * 50)
    print("ETAPA 4 — CLASSIFICAÇÃO DE TEMAS")
    print("=" * 50)

    if df is None:

        df = carregar_dados(CAMINHO_LIMPO)

    df_rotuladas, df_sem_categoria = separar_noticias(df)

    print(f"Notícias rotuladas: {len(df_rotuladas)}")

    print(
        f"Notícias sem categoria: {len(df_sem_categoria)}"
    )

    print(
        f"Categorias: {df_rotuladas['categoria'].nunique()}"
    )

    print("\nDistribuição das categorias:\n")

    print(
        df_rotuladas["categoria"].value_counts()
        .to_string()
    )

    df_metricas, df_oof = avaliar_modelos(df_rotuladas)

    exibir_avaliacao(df_metricas, df_oof)

    if somente_avaliar:

        print("\nAvaliação concluída com sucesso.")

        return

    df_previsoes = gerar_previsoes(
        df_rotuladas,
        df_sem_categoria
    )

    validar_previsoes(
        df_previsoes,
        df_sem_categoria,
        df_rotuladas
    )

    CAMINHO_PREVISOES.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df_previsoes.to_csv(
        CAMINHO_PREVISOES,
        index=False,
        encoding="utf-8"
    )

    print("\nPrevisões geradas:\n")

    print(df_previsoes.to_string(index=False))

    print(f"\nArquivo gerado: {CAMINHO_PREVISOES}")

    print("Etapa 4 concluída com sucesso.")

    return df_previsoes


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Classificador de notícias econômicas"
    )

    parser.add_argument(
        "--avaliar",
        action="store_true",
        help="Executa somente a avaliação dos modelos."
    )

    args = parser.parse_args()

    executar_classificacao(
        somente_avaliar=args.avaliar
    )