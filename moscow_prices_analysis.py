import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score

df = pd.read_csv('data_moscow.csv')
df = df.dropna()

print("Первые 5 строк данных:")
print(df.head())

X = df[['Area']]
Y = df['Price']

model = LinearRegression()
model.fit(X, Y)
y_pred = model.predict(X)

print("\nЛинейная регрессия (только площадь)")
print(f"Коэффициент: {model.coef_[0]:.2f}")
print(f"Свободный член: {model.intercept_:.2f}")
print(f"R²: {r2_score(Y, y_pred):.4f}")

plt.figure(figsize=(10, 6))
plt.scatter(X, Y, alpha=0.5, s=20, label='Реальные цены')
plt.plot(X, y_pred, 'r-', label='Предсказания')
plt.xlabel('Площадь (кв.м)')
plt.ylabel('Цена (руб)')
plt.title('Зависимость цены от площади')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

X2 = df[['Area', 'Minutes to metro']]

model2 = LinearRegression()
model2.fit(X2, Y)
y_pred2 = model2.predict(X2)

print("\nЛинейная регрессия (площадь + время до метро)")
print(f"Коэффициенты: {model2.coef_}")
print(f"Свободный член: {model2.intercept_:.2f}")
print(f"R²: {r2_score(Y, y_pred2):.4f}")

poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X2)

model_poly = LinearRegression()
model_poly.fit(X_poly, Y)
y_pred_poly = model_poly.predict(X_poly)

print("\nПолиномиальная регрессия (степень 2)")
print(f"Признаков стало: {X_poly.shape[1]}")
print(f"R²: {r2_score(Y, y_pred_poly):.4f}")

poly3 = PolynomialFeatures(degree=3)
X_poly3 = poly3.fit_transform(X2)

model_poly3 = LinearRegression()
model_poly3.fit(X_poly3, Y)
y_pred_poly3 = model_poly3.predict(X_poly3)

print("\nПолиномиальная регрессия (степень 3)")
print(f"Признаков стало: {X_poly3.shape[1]}")
print(f"R²: {r2_score(Y, y_pred_poly3):.4f}")

print("\nСравнение R²:")
print(f"1. Только площадь:                    {r2_score(Y, y_pred):.4f}")
print(f"2. Площадь + время до метро:          {r2_score(Y, y_pred2):.4f}")
print(f"3. Полиномиальная (степень 2):        {r2_score(Y, y_pred_poly):.4f}")
print(f"4. Полиномиальная (степень 3):        {r2_score(Y, y_pred_poly3):.4f}")