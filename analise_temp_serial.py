import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.api import ExponentialSmoothing

# --- Gerando dados de temperatura simulados ---

""" date_rng = pd.date_range(start='2025-08-01', end='2025-08-31', freq='h')

trend = np.linspace(30, 35, len(date_rng))

seasonality = np.sin(np.arange(len(date_rng)) * 2 * np.pi / 24) * 2

noise = np.random.normal(0, 0.5, len(date_rng))

temperatura = trend + seasonality + noise

df_temp = pd.DataFrame({'Temperatura (°C)': temperatura}, index=date_rng)
df_temp.index.name = 'Data e Hora'
df_temp.to_csv('leituras_sensores.csv')

print("Arquivo 'leituras_sensores.csv' criado com sucesso!") """

# --- Carregando e analisando os dados ---

# Lemos o arquivo CSV que acabamos de criar.
df_loaded = pd.read_csv('leituras_sensores.csv', index_col='Data e Hora', parse_dates=True)

# 1. Visualizando a série temporal completa
plt.figure(figsize=(12, 6))
plt.plot(df_loaded['Temperatura (°C)'])
plt.title('Leituras de Temperatura do Motor (Mês Completo)')
plt.xlabel('Data')
plt.ylabel('Temperatura (°C)')
plt.grid(True)
plt.show()

# 2. Decompondo a série temporal
# Usamos o seasonal_decompose para separar os componentes que criamos artificialmente.
# O período (period=24) informa que a sazonalidade se repete a cada 24 pontos (horas).
decomposition = seasonal_decompose(df_loaded['Temperatura (°C)'], model='additive', period=24)

# Plotando os componentes decompostos
fig = decomposition.plot()
fig.set_size_inches(12, 8)
plt.show()

# --- Treinando o modelo e fazendo previsões ---

# Instanciamos o modelo, informando os componentes que observamos.
model = ExponentialSmoothing(
    df_loaded['Temperatura (°C)'], 
    trend='add', 
    seasonal='add', 
    seasonal_periods=24
)

# Treinamos o modelo.
fit_model = model.fit()

# Fazemos previsões para as próximas 48 horas.
forecast = fit_model.forecast(48)

# --- Visualizando os resultados ---
plt.figure(figsize=(12, 6))

# Plotamos os últimos 5 dias de dados históricos
ultimos_5_dias = df_loaded[df_loaded.index >= df_loaded.index.max() - pd.Timedelta(days=5)]
plt.plot(ultimos_5_dias['Temperatura (°C)'], label='Dados Históricos')

# Plotamos a previsão
plt.plot(forecast, label='Previsão', linestyle='--')

plt.title('Previsão de Temperatura vs. Dados Históricos')
plt.xlabel('Data')
plt.ylabel('Temperatura (°C)')
plt.legend()
plt.grid(True)
plt.show()

# Imprimimos as previsões numéricas
print("Previsões de temperatura para as próximas 48 horas:")
print(forecast)