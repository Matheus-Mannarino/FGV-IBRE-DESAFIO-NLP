"""Pipeline principal do desafio técnico FGV IBRE."""

from src.limpeza import executar_limpeza

from src.embeddings import (
    carregar_modelo,
    executar_embeddings
)

from src.busca_semantica import executar_busca

from src.classificacao import executar_classificacao


def main():

    """Executa as quatro etapas do desafio."""

    print("=" * 60)
    print("FGV IBRE — DESAFIO DE CIÊNCIA DE DADOS")
    print("=" * 60)

    df = executar_limpeza()

    modelo = carregar_modelo()

    embeddings = executar_embeddings(
        df=df,
        modelo=modelo
    )

    executar_busca(
        df=df,
        embeddings=embeddings,
        modelo=modelo
    )

    executar_classificacao(df=df)

    print("\n" + "=" * 60)
    print("PIPELINE CONCLUÍDO COM SUCESSO")
    print("=" * 60)


if __name__ == "__main__":
    main()