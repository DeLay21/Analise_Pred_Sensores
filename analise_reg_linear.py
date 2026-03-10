import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# # --- Gerando dados de máquinas simulados --- 
 
# # Definimos o número de amostras (leituras de diferentes máquinas/momentos). 
# num_amostras = 200 
 
# # Geramos a velocidade de operação (RPM) de forma aleatória entre 1000 e 5000. 
# velocidade_rpm = np.random.uniform(1000, 5000, num_amostras) 
 
# # Geramos a idade das máquinas em anos, de 0 a 10. 
# idade_anos = np.random.uniform(0, 10, num_amostras) 

# # Criamos uma fórmula para o consumo de energia. 
# # Consumo base + impacto da velocidade + impacto da idade + ruído aleatório. 
# # Máquinas mais velhas e mais rápidas consomem mais. 
# consumo_energia = 20 + (velocidade_rpm * 0.05) + (idade_anos * 2.5) + np.random.normal(0, 5, num_amostras) 

# # Criamos um DataFrame e salvamos em um arquivo CSV. 
# df_maquinas = pd.DataFrame({ 
#     'Velocidade_RPM': velocidade_rpm, 
#     'Idade_Anos': idade_anos, 
#     'Consumo_Energia_kWh': consumo_energia 
# }) 

# df_maquinas.to_csv('dados_maquinas.csv', index=False) 

# print("Arquivo 'dados_maquinas.csv' criado com sucesso.") 
# print(df_maquinas.head()) 


# --- Carregando os dados e treinando o modelo --- 
# Lemos o arquivo CSV que acabamos de criar. 
df_loaded = pd.read_csv('dados_maquinas.csv') 

 

# 1. Separar as variáveis de entrada (X) e a variável de saída (y). 
X = df_loaded[['Velocidade_RPM', 'Idade_Anos']] # Nossas "causas" 
y = df_loaded['Consumo_Energia_kWh']             # Nosso "efeito" 

# 2. Dividir os dados em conjuntos de treino e teste. 
# O modelo treina com 80% dos dados e testamos sua performance nos 20% restantes. 

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42) 

# 3. Instanciar e treinar o modelo de Regressão Linear. 
# O método .fit() "aprende" a relação a partir dos dados de treino. 

model = LinearRegression() 

model.fit(X_train, y_train) 
# 4. Fazer previsões com os dados de teste. 

y_pred = model.predict(X_test) 

# 5. Avaliar a performance do modelo. 
mse = mean_squared_error(y_test, y_pred) 
r2 = r2_score(y_test, y_pred) 
print(f"\nErro Quadrático Médio (MSE): {mse:.2f}") 
print(f"Coeficiente de Determinação (R²): {r2:.2f}") 

# Exemplo prático: prever o consumo para uma nova máquina. 
# Máquina com 4000 RPM e 5 anos de idade. 

nova_maquina = [[4000, 5]] 
consumo_previsto = model.predict(nova_maquina) 

print(f"\nPrevisão de consumo para a nova máquina: {consumo_previsto[0]:.2f} kWh")

# --- Coeficientes do modelo ----
coeficientes = model.coef_
intercepto = model.intercept_

print("Coeficientes (peso das variáveis):")
for nome, valor in zip(['Velocidade_RPM', 'Idade_Anos'], coeficientes):
    print(f"{nome}: {valor:.4f}")

print(f"Intercepto (termo constante): {intercepto:.4f}")

# Fórmula da previsão
print(f"\nFórmula aproximada do modelo:")
print(f"Consumo_Energia_kWh = {intercepto:.2f} + ({coeficientes[0]:.2f} * Velocidade_RPM) + ({coeficientes[1]:.2f} * Idade_Anos)")