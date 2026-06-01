# KNN — Breast Cancer (Scikit-learn)

Implementando o algoritmo **K-Nearest Neighbors (KNN)** aplicado ao dataset `Breast Cancer Wisconsin` do próprio Scikit-learn.

Por Afonso Luiz Soares Batista

## Descrição do Projeto

Este notebook implementa um pipeline completo de classificação binária utilizando o algoritmo **K-Nearest Neighbors**, desde a análise exploratória até a avaliação final do modelo, com foco em boas práticas de pré-processamento e seleção de hiperparâmetros.

**Objetivo:** Prever se um tumor é **maligno ou benigno** com base em características extraídas de imagens de biópsias de tecido mamário.

## Dataset

| Atributo | Valor |
|----------|-------|
| **Fonte** | Scikit-learn — `sklearn.datasets.load_breast_cancer()` |
| **Amostras** | 569 pacientes |
| **Features** | 30 colunas numéricas |
| **Classes** | 2 (Maligno / Benigno) |
| **Valores nulos** | 0 |

### Colunas do Dataset

| Coluna | Tipo | Descrição |
|--------|------|-----------|
| `mean radius` | float | Raio médio do núcleo celular |
| `mean texture` | float | Textura média (desvio padrão dos valores de escala de cinza) |
| `mean perimeter` | float | Perímetro médio do núcleo |
| `mean area` | float | Área média do núcleo |
| `mean smoothness` | float | Variação local nos comprimentos dos raios |
| `mean compactness` | float | Perímetro² / área − 1.0 |
| `mean concavity` | float | Severidade das porções côncavas do contorno |
| `mean concave points` | float | Número de porções côncavas do contorno |
| `mean symmetry` | float | Simetria do núcleo |
| `mean fractal dimension` | float | "Aproximação da costa" − 1 |
| *(+ 20 features derivadas)* | float | Erro padrão e piores valores das 10 features acima |
| `target` | int | **Target** — 0 = Maligno / 1 = Benigno |

## Estrutura do Notebook

```
KNN_BreastCancer.ipynb
│
├── 1. Informações Gerais sobre o Dataset
│   └── Shape, classes, distribuição e lista de features
│
├── 2. Análise Exploratória dos Dados
│   ├── Distribuição das classes
│   ├── Boxplot das principais features por classe
│   └── Top 10 features por correlação com o target
│
├── 3. Pré-processamento com StandardScaler
│   └── Justificativa: KNN é sensível à escala (distância Euclidiana)
│
├── 4. Treinamento do KNN — K de 1 a 20
│   └── Acurácia de treino e teste tabeladas por K
│
├── 5. Gráfico Acurácia × K e Escolha do Melhor K
│   └── Visualização do trade-off viés-variância
│
├── 6. Classification Report do Modelo Final
│   ├── Precision, Recall e F1-Score por classe
│   └── Matriz de confusão
│
└── 7. Conclusão
```

## Por que o StandardScaler é obrigatório para o KNN?

O KNN classifica amostras com base na **distância Euclidiana** entre pontos. Features com escalas diferentes distorcem esse cálculo — por exemplo, `mean area` (143–2501) dominaria completamente `mean smoothness` (0.05–0.16) sem normalização.

O `StandardScaler` transforma cada feature para **média = 0 e desvio padrão = 1**, garantindo contribuição igualitária de todas as variáveis.

> ⚠️ O `fit` do scaler é realizado **apenas no conjunto de treino** para evitar *data leakage*.

## Pré-requisitos

- Python 3.10+
- pip

## Instalação

Clone o repositório e instale as dependências:

```bash
# Clonar
git clone <seu-repo>
cd knn_breast_cancer

# Ativar ambiente virtual
# Windows
.\.venv\Scripts\Activate

# macOS/Linux
source .venv/bin/activate

# Instalar pacotes
pip install scikit-learn pandas matplotlib seaborn notebook ipykernel
```

## Executar o Notebook

```bash
jupyter notebook KNN_BreastCancer.ipynb
```

Ou no **VS Code:**
- Abra o arquivo `.ipynb` no VS Code
- Clique em **Run All** ou execute célula por célula

## Resultados

| Etapa | Detalhe |
|-------|---------|
| Divisão treino/teste | 80% / 20% estratificado |
| Melhor K encontrado | Determinado pelo gráfico Acurácia × K |
| Métrica principal | Acurácia no conjunto de teste |
| Pré-processamento | `StandardScaler` (fit only on train) |
