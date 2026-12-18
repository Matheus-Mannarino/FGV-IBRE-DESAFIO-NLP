# Desafio Técnico — Ciência de Dados | FGV IBRE

Solução de Processamento de Linguagem Natural (NLP) para recuperação semântica de informações e classificação temática de notícias econômicas, desenvolvida para o desafio técnico do processo seletivo de estágio em Ciência de Dados da FGV IBRE.

## Objetivo

O projeto busca automatizar a organização e a recuperação de informações em um acervo de notícias econômicas, utilizando técnicas de tratamento textual, modelos de linguagem e aprendizado de máquina supervisionado.

A solução contempla quatro etapas principais:

1. Limpeza e tratamento dos dados.
2. Geração de embeddings textuais.
3. Implementação de um motor de busca semântica.
4. Classificação supervisionada de notícias sem categoria.

Como análise complementar, foram realizadas comparações entre representações lexicais e semânticas em tarefas de busca e classificação.

## Principais resultados

| Indicador | Resultado |
|---|---:|
| Notícias tratadas | 61 |
| Dimensionalidade dos embeddings | 384 |
| nDCG@3 da busca semântica | 0,7784 |
| Acurácia do classificador TF-IDF + LinearSVC | 72,92% |
| F1 Macro do classificador TF-IDF + LinearSVC | 0,6653 |
| Acurácia da classificação com embeddings | 85,42% |
| F1 Macro da classificação com embeddings | 0,8458 |
| Notícias classificadas | 13 |
| Testes automatizados aprovados | 29/29 |

## Tecnologias utilizadas

- Python 3.13.7
- Pandas
- NumPy
- BeautifulSoup
- Sentence Transformers
- Scikit-learn
- Matplotlib
- Seaborn
- Jupyter Notebook
- Pytest

## Arquitetura da solução

```mermaid
flowchart TD
    A[Notícias brutas] --> B[Limpeza e tratamento]
    B --> C[Notícias tratadas]
    C --> D[Multilingual E5 Small]
    D --> E[Embeddings]
    E --> F[Busca semântica]
    C --> G[TF-IDF]
    G --> H[LinearSVC]
    H --> I[Previsões de categoria]
    E --> J[Classificação com embeddings - bônus]
```

## Estrutura do repositório

```text
FGV-IBRE-DESAFIO-NLP/
├── dados/
│   ├── noticias_brutas.json
│   └── noticias_limpas.json
├── notebooks/
│   ├── analise_exploratoria.ipynb
│   ├── analise_embeddings.ipynb
│   ├── analise_busca.ipynb
│   ├── analise_classificacao.ipynb
│   └── analise_classificacao_embeddings.ipynb
├── resultados/
│   ├── embeddings.npz
│   ├── resultados_busca.json
│   └── previsoes.csv
├── src/
│   ├── __init__.py
│   ├── limpeza.py
│   ├── embeddings.py
│   ├── busca_semantica.py
│   └── classificacao.py
├── tests/
│   ├── test_limpeza.py
│   └── test_pipeline.py
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

O arquivo `embeddings.npz` é gerado durante a execução
do pipeline e não é versionado no Git.

---

## 1. Limpeza e tratamento dos dados

A base original, fornecida pelo desafio, contém 63 notícias
fictícias relacionadas à economia brasileira em 2024.

Cada documento possui os seguintes campos:

- `id`: identificador da notícia;
- `titulo`: título da notícia;
- `texto`: conteúdo textual;
- `categoria`: tema econômico;
- `data`: data de publicação;
- `fonte`: origem da notícia.

### Decisões de tratamento

Durante a análise exploratória, foram identificados elementos
HTML, entidades HTML, espaços inconsistentes, metadados
editoriais incorporados aos textos e notícias duplicadas.

O pipeline de limpeza realiza:

- Remoção de tags HTML e elementos não textuais.
- Decodificação de entidades HTML.
- Remoção de conteúdos editoriais e links.
- Normalização Unicode e de espaços em branco.
- Identificação e remoção de notícias duplicadas.
- Preservação das informações semânticas, acentos,
  pontuações e valores numéricos.

Optou-se por não aplicar stemming, lematização ou remoção
generalizada de stopwords nesta etapa, preservando o contexto
necessário para o modelo de linguagem.

As duplicatas foram identificadas pelo conteúdo textual
tratado, priorizando a notícia da fonte original.

Os registros de IDs 32 e 52 foram removidos por duplicidade.

O registro de ID 47, cujo conteúdo é apenas "Dólar.",
foi preservado por representar um documento válido,
embora com pouca informação semântica.

### Resultado do tratamento

| Indicador | Quantidade |
|---|---:|
| Registros originais | 63 |
| Duplicatas removidas | 2 |
| Registros tratados | 61 |
| Notícias rotuladas | 48 |
| Notícias sem categoria | 13 |

As seis categorias existentes possuem oito notícias
rotuladas cada, caracterizando uma distribuição balanceada.

Os dados tratados foram exportados para
`dados/noticias_limpas.json`.

---

## 2. Geração de embeddings

O modelo selecionado foi o
[intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small),
utilizando a biblioteca Sentence Transformers.

### Justificativa da escolha

A escolha considerou:

- Suporte multilíngue, incluindo português.
- Adequação a tarefas de recuperação de informação.
- Representações densas de 384 dimensões.
- Possibilidade de execução local em CPU.
- Ausência de dependência de APIs pagas ou chaves de acesso.

Cada documento é representado pela combinação do título
e do texto tratado, precedida pelo prefixo `passage:`.
As consultas utilizam o prefixo `query:`.

Os embeddings foram normalizados pela norma L2,
permitindo a comparação por similaridade do cosseno.

### Características dos embeddings

| Indicador | Resultado |
|---|---:|
| Documentos representados | 61 |
| Formato da matriz | 61 × 384 |
| Tipo dos dados | float32 |
| Tamanho da matriz | 91,50 KiB |
| Quantidade média de tokens | 105,46 |
| Quantidade máxima de tokens | 138 |
| Limite de tokens do modelo | 512 |
| Documentos acima do limite | 0 |

Nenhum documento precisou ser truncado.

Também foram realizadas validações de dimensionalidade,
valores inválidos, normalização dos vetores e correspondência
entre os identificadores das notícias e seus embeddings.

### Análise semântica

A similaridade média entre notícias da mesma categoria
foi de 0,8529, enquanto a média entre categorias distintas
foi de 0,8216.

Esse resultado sugere que os embeddings capturam parte
da estrutura temática do corpus, embora exista sobreposição
entre os temas econômicos.

Uma projeção PCA foi utilizada para exploração visual
dos embeddings. Os dois componentes principais explicaram
15,10% da variância total, razão pela qual a visualização
deve ser interpretada apenas de forma exploratória.

---

## 3. Busca semântica

O motor de busca recebe uma consulta em linguagem natural,
gera seu embedding e calcula a similaridade do cosseno
com os vetores de todas as notícias.

Os três documentos mais similares são retornados,
acompanhados de seus identificadores, títulos e scores.

### Resultados das consultas

#### Consulta 1 — Déficit fiscal e endividamento do governo

| Posição | ID | Notícia | Similaridade |
|---:|---:|---|---:|
| 1 | 40 | Governo central tem déficit primário de R$ 18,4 bilhões em maio | 0,8789 |
| 2 | 60 | Dívida bruta do governo geral sobe para 78,1% do PIB | 0,8714 |
| 3 | 1 | Despesa com juros da dívida pública chega a 6,2% do PIB em doze meses | 0,8711 |

A consulta apresentou os resultados mais diretamente
alinhados à intenção de busca.

#### Consulta 2 — Queda da atividade industrial

| Posição | ID | Notícia | Similaridade |
|---:|---:|---|---:|
| 1 | 48 | Produção industrial recua 0,9% em abril e interrompe sequência de altas | 0,9020 |
| 2 | 63 | Indústria fecha vagas em dois meses seguidos, mostram dados do Caged | 0,8910 |
| 3 | 33 | Taxa de desocupação cai para 6,6% no trimestre encerrado em abril | 0,8633 |

Os dois primeiros resultados apresentam relações com
a atividade industrial. O terceiro possui uma associação
mais genérica com o mercado de trabalho.

#### Consulta 3 — Valorização do dólar e impacto nas exportações

| Posição | ID | Notícia | Similaridade |
|---:|---:|---|---:|
| 1 | 47 | Nota curta | 0,8595 |
| 2 | 22 | Dólar fecha acima de R$ 5,50 com aversão a risco no exterior | 0,8578 |
| 3 | 61 | Banco Central faz leilão de linha de US$ 2 bilhões para conter volatilidade do câmbio | 0,8546 |

A recuperação da notícia de ID 47 evidencia uma limitação
do mecanismo: similaridade semântica não implica
necessariamente qualidade ou suficiência informacional.

Os resultados abordam principalmente o câmbio, mas não
respondem completamente à relação entre valorização
do dólar e exportações.

#### Consulta 4 — Perda do poder de compra das famílias

| Posição | ID | Notícia | Similaridade |
|---:|---:|---|---:|
| 1 | 6 | Real tem a maior desvalorização entre moedas emergentes em 2024 | 0,8510 |
| 2 | 28 | Subutilização da força de trabalho cai para 15,7% e é a menor desde 2015 | 0,8450 |
| 3 | 56 | IPCA de março desacelera para 0,16% com alívio nos preços de alimentos | 0,8436 |

Os resultados apresentam associações contextuais com
câmbio, preços e mercado de trabalho, embora nenhum
responda diretamente à intenção completa da consulta.

### Comparação com busca lexical

Como análise complementar, foi implementada uma busca
baseada em TF-IDF e similaridade do cosseno.

Os resultados dos dois métodos foram reunidos em 19 pares
únicos de consulta e notícia, submetidos à avaliação manual
de relevância em uma escala ordinal:

- 0: não relevante;
- 1: parcialmente relevante;
- 2: diretamente relevante.

| Métrica | TF-IDF | Multilingual E5 Small |
|---|---:|---:|
| Precision@3 (relevância = 2) | 0,2500 | **0,3333** |
| Proporção de relevância ≥ 1 no Top 3 | 0,6667 | **0,7500** |
| nDCG@3 | 0,6192 | **0,7784** |

A busca semântica apresentou desempenho superior nas três
métricas, com aumento relativo de aproximadamente 25,71%
no nDCG@3.

A comparação possui caráter exploratório, devido ao número
reduzido de consultas, à subjetividade dos julgamentos
de relevância e à construção do ranking ideal a partir
apenas dos documentos recuperados pelos dois métodos.

Os scores de similaridade não são probabilidades e seus
valores absolutos não devem ser comparados diretamente
entre diferentes representações textuais.

---

## 4. Classificação supervisionada

Para a classificação das notícias sem categoria, foi
utilizada a representação TF-IDF em conjunto com
o classificador LinearSVC.

### Metodologia

- Entrada: título e texto tratado da notícia.
- Vetorização: TF-IDF com unigramas.
- Classificador: LinearSVC, com C = 1,0.
- Baseline: DummyClassifier (`most_frequent`).
- Validação: Stratified K-Fold com quatro folds.
- Random state: 42.
- Métrica principal: F1 Macro.

O LinearSVC foi escolhido por sua adequação a tarefas
de classificação textual com representações esparsas
e de alta dimensionalidade.

A validação cruzada estratificada permite utilizar
36 notícias para treinamento e 12 para validação
em cada fold, preservando a distribuição das categorias.

O TF-IDF e o classificador foram integrados em um Pipeline
do scikit-learn, garantindo que o vocabulário e os pesos
TF-IDF sejam ajustados somente com o conjunto de
treinamento de cada fold, evitando vazamento de dados.

O F1 Macro foi escolhido como métrica principal por
atribuir a mesma importância a todas as categorias.

### Resultados da validação cruzada

Os valores apresentados correspondem à média dos
quatro folds.

| Métrica | DummyClassifier | LinearSVC |
|---|---:|---:|
| Accuracy | 0,1667 | **0,7292** |
| Precision Macro | 0,0278 | **0,6458** |
| Recall Macro | 0,1667 | **0,7292** |
| F1 Macro | 0,0476 | **0,6653** |

### Desempenho por categoria

Resultados agregados das 48 previsões out-of-fold.

| Categoria | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Atividade Econômica | 0,2500 | 0,1250 | 0,1667 |
| Contas Públicas | 0,7778 | 0,8750 | 0,8235 |
| Inflação | 0,7273 | 1,0000 | 0,8421 |
| Mercado de Trabalho | 0,8333 | 0,6250 | 0,7143 |
| Política Monetária | 0,8000 | 1,0000 | 0,8889 |
| Setor Externo e Câmbio | 0,7500 | 0,7500 | 0,7500 |

### Análise dos erros

Das 48 notícias avaliadas, 35 foram classificadas
corretamente e 13 incorretamente.

A categoria Atividade Econômica apresentou a maior
dificuldade, concentrando sete dos 13 erros.

Uma possível explicação é sua abrangência temática e
a sobreposição de vocabulário com outras categorias.

Por exemplo, uma notícia sobre o IBC-Br foi classificada
como Política Monetária, enquanto uma notícia sobre
reajustes salariais acima da inflação foi classificada
como Inflação.

Esses casos ilustram a dificuldade de distinguir o tema
principal de assuntos secundários relacionados.

O desvio-padrão da acurácia entre os folds foi de 0,1250,
indicando sensibilidade à composição dos conjuntos de
treinamento, em razão do tamanho reduzido da base.

### Previsões finais

Após a avaliação, o modelo foi treinado utilizando
todas as 48 notícias rotuladas.

As categorias das 13 notícias restantes foram previstas
e exportadas para:

`resultados/previsoes.csv`

O arquivo contém exclusivamente as colunas solicitadas:

- `id`
- `categoria_prevista`

A avaliação qualitativa indicou coerência temática
nas previsões, mas a ausência de rótulos verdadeiros
impede a mensuração de sua acurácia.

Também foram analisadas as margens entre os dois maiores
scores de decisão do LinearSVC, identificando maior
ambiguidade nas notícias de IDs 31, 47 e 4.

Essas margens não representam probabilidades calibradas
de acerto. A confiança nas previsões deve ser moderada,
especialmente em documentos curtos ou de temas abrangentes.

---

## 5. Experimento bônus — Classificação com embeddings

Foi realizado um experimento complementar utilizando os
embeddings do Multilingual E5 Small como representação
alternativa ao TF-IDF.

Para controlar a comparação, foram mantidos o LinearSVC,
os hiperparâmetros e as mesmas divisões de validação
cruzada estratificada.

| Métrica | TF-IDF + LinearSVC | Embeddings + LinearSVC |
|---|---:|---:|
| Accuracy | 0,7292 | **0,8542** |
| Precision Macro | 0,6458 | **0,8958** |
| Recall Macro | 0,7292 | **0,8542** |
| F1 Macro | 0,6653 | **0,8458** |
| Desvio-padrão do F1 Macro | 0,1547 | **0,0827** |

Os embeddings proporcionaram uma redução de 46,15%
no número de erros, passando de 13 para sete.

Na comparação individual das previsões:

- 34 notícias foram classificadas corretamente
  por ambos os métodos;
- sete erros do TF-IDF foram corrigidos pelos embeddings;
- seis notícias permaneceram incorretas;
- uma notícia correta no TF-IDF passou a ser
  classificada incorretamente.

O maior ganho ocorreu em Atividade Econômica,
cujo F1-score agregado aumentou de 0,1667 para 0,7692.

A representação semântica apresentou ganhos em cinco das
seis categorias, além de menor variabilidade entre os folds
avaliados.

O experimento possui caráter exploratório e não constitui
uma validação independente dos resultados.

O arquivo oficial de previsões foi mantido com o modelo
TF-IDF + LinearSVC, conforme solicitado no desafio.

---

## 6. Limitações e melhorias futuras

Apesar dos resultados obtidos, a solução apresenta
limitações:

- Tamanho reduzido do conjunto de notícias rotuladas.
- Sobreposição temática entre categorias econômicas.
- Ausência de um conjunto de teste externo independente.
- Documentos com conteúdo textual insuficiente.
- Quantidade limitada de consultas avaliadas.
- Subjetividade dos julgamentos manuais de relevância.

Como possibilidades de evolução, destacam-se:

- Ampliação da base de notícias rotuladas.
- Validação em novas consultas e documentos.
- Estratégias híbridas de busca lexical e semântica.
- Critérios adicionais de qualidade documental.
- Investigação de classificação multirrótulo.
- Calibração de probabilidades com dados adequados.

---

## 7. Como executar

### Pré-requisitos

O projeto foi desenvolvido e testado em Windows,
utilizando Python 3.13.7.

O modelo de linguagem é executado localmente em CPU.
É necessária conexão com a internet para o primeiro
download dos pesos do modelo.

### Clonar o repositório

```bash
git clone https://github.com/Matheus-Mannarino/FGV-IBRE-DESAFIO-NLP.git
cd FGV-IBRE-DESAFIO-NLP
```

### Criar um ambiente virtual

```bash
python -m venv .venv
```

Ativação no Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Ativação no Linux ou macOS:

```bash
source .venv/bin/activate
```

### Instalar as dependências

```bash
python -m pip install -r requirements.txt
```

### Executar o pipeline completo

```bash
python main.py
```

Esse comando executa as quatro etapas obrigatórias
e gera os respectivos arquivos de saída.

### Executar as etapas individualmente

```bash
python -m src.limpeza
python -m src.embeddings
python -m src.busca_semantica
python -m src.classificacao
```

### Realizar uma busca personalizada

Após gerar os embeddings:

```bash
python -m src.busca_semantica --consulta "aumento da taxa de juros"
```

### Avaliar o classificador sem gerar novas previsões

```bash
python -m src.classificacao --avaliar
```

### Executar os testes

```bash
python -m pytest -v
```

A suíte possui 29 testes automatizados, abrangendo
tratamento textual, integridade dos dados, validação
dos embeddings, similaridade, ordenação dos resultados,
avaliação dos classificadores e geração das previsões.

Todos os 29 testes foram aprovados no ambiente
de desenvolvimento.

### Executar os notebooks

Os notebooks presentes no diretório `notebooks/`
documentam os experimentos, visualizações e análises
complementares.

Para reproduzi-los, execute inicialmente o pipeline
principal e selecione o kernel correspondente
ao ambiente virtual.

---

## Referência

[Repositório oficial do desafio técnico — FGV IBRE](https://github.com/MateusRestier/desafio-ciencia-de-dados-ibre)

Os dados utilizados foram disponibilizados pelo desafio
e correspondem a notícias fictícias.

## Autor

**Matheus Mannarino**

Graduando em Ciência de Dados e Inteligência Artificial — Ibmec.

[GitHub](https://github.com/Matheus-Mannarino)