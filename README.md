# Análise Preditiva de Sensores Industriais

Este projeto tem como objetivo aplicar técnicas de Machine Learning e Análise de Dados para prever o comportamento de equipamentos industriais simulados. Através da análise preditiva de sensores, o projeto busca identificar padrões de consumo de energia e prever variações de temperatura em motores, auxiliando na manutenção preditiva e na otimização de recursos.

Para o desenvolvimento, foram utilizadas as bibliotecas **NumPy, Pandas, Scikit-Learn, Statsmodels e Matplotlib**. O projeto está dividido em dois módulos principais de análise:

### 1. Previsão de Consumo de Energia (Regressão Linear)

Neste módulo, simulamos a operação de maquinários industriais para entender o impacto da velocidade de operação e do tempo de vida útil no consumo de energia. 
* **Objetivo:** Prever o consumo de energia (em kWh) com base na velocidade da máquina (RPM) e na sua idade (em anos).
* **Modelo Utilizado:** Regressão Linear Múltipla (`LinearRegression` do *Scikit-Learn*).
* **Mecânica:** O algoritmo estabelece a relação entre as variáveis independentes (causas) e a variável dependente (efeito), gerando uma equação preditiva com a seguinte estrutura:

  `Consumo = β0 + (β1 * RPM) + (β2 * Idade)`

  *(Onde β0 é o intercepto/valor base, e β1, β2 são os pesos/coeficientes de cada variável).*

### 2. Análise e Previsão de Temperatura (Séries Temporais)

Nesta etapa, focamos no monitoramento da saúde de um motor através da leitura contínua de sua temperatura ao longo de um mês.
* **Objetivo:** Treinar um modelo capaz de prever a temperatura do motor nas próximas 48 horas, reconhecendo padrões de comportamento ao longo do tempo.
* **Técnicas Utilizadas:** Decomposição de Séries Temporais e Suavização Exponencial (Holt-Winters) utilizando o `statsmodels`.
* **Mecânica:** A série temporal gerada simula um cenário real contendo **tendência** (aquecimento gradual), **sazonalidade** (ciclos de operação de 24 horas) e **ruído** (variações aleatórias). O modelo é treinado para isolar esses componentes e gerar uma previsão confiável para o futuro imediato do equipamento.

---

## 🚀 Pré-requisitos e Instalação

Para rodar este projeto na sua máquina, você precisará do Python instalado e das bibliotecas de análise de dados. 

1. Clone este repositório:
   ```bash
   git clone [https://github.com/DeLay21/Analise_Pred_Sensores.git](https://github.com/DeLay21/Analise_Pred_Sensores.git)
   cd Analise_Pred_Sensores

2. (Opcional) Crie um ambiente virtual para não gerar conflito com outras bibliotecas:
    ```bash
    python -m venv venv
    source venv/bin/activate  # No Windows use: venv\Scripts\activate

3. pip install pandas numpy scikit-learn matplotlib statsmodels
    ```bash
    pip install pandas numpy scikit-learn matplotlib statsmodels
