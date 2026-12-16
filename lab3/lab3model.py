import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_squared_error


df = pd.read_excel('k.xlsx')

column_mapping = {
    'X1Непрерывная относительная компактность': 'X1',
    'X2Непрерывная площадь поверхности': 'X2',
    'X3Непрерывная площадь стен': 'X3',
    'X4Непрерывная площадь крыши': 'X4',
    'X5Непрерывная общая высота': 'X5',
    'X6Целочисленная ориентация': 'X6',
    'X7Непрерывная площадь остекления': 'X7',
    'X8Целочисленное распределение площади остекления': 'X8',
    'Y1Целевая непрерывная тепловая нагрузка': 'Y1',
    'Y2Целевая непрерывная холодовая нагрузка': 'Y2'
}
df = df.rename(columns=column_mapping)

X = df[['X1', 'X2', 'X3', 'X4', 'X5', 'X6', 'X7', 'X8']]
y = df['Y2'] 

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


degrees = np.arange(1, 6)

train_scores = []
test_scores = []
train_mse = []
test_mse = []


for d in degrees:
    
    model = make_pipeline(
        StandardScaler(), 
        PolynomialFeatures(degree=d), 
        LinearRegression()
    )
    
    model.fit(X_train, y_train)
    
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
   
    train_scores.append(r2_score(y_train, y_train_pred))
    test_scores.append(r2_score(y_test, y_test_pred))
    
    
    train_mse.append(mean_squared_error(y_train, y_train_pred))
    test_mse.append(mean_squared_error(y_test, y_test_pred))


fig, ax1 = plt.subplots(figsize=(10, 6))


color_r2 = 'tab:blue'
ax1.set_xlabel('Степень полиномиальной функции', fontsize=12)
ax1.set_ylabel('Точность (R²)', color=color_r2, fontsize=12)
ax1.plot(degrees, train_scores, marker='o', color='blue', label='Train R²', linewidth=2)
ax1.plot(degrees, test_scores, marker='s', color='red', label='Test R²', linewidth=2)
ax1.tick_params(axis='y', labelcolor=color_r2)
ax1.set_xticks(degrees)
ax1.set_ylim(0.0, 1.05)
ax1.grid(True, linestyle='--', alpha=0.7)


ax2 = ax1.twinx()  
color_mse = 'tab:green'
ax2.set_ylabel('Ошибка (MSE)', color=color_mse, fontsize=12)
ax2.plot(degrees, train_mse, marker='^', color='darkblue', linestyle='--', label='Train MSE')
ax2.plot(degrees, test_mse, marker='v', color='darkred', linestyle='--', label='Test MSE')
ax2.tick_params(axis='y', labelcolor=color_mse)


lines_1, labels_1 = ax1.get_legend_handles_labels()
lines_2, labels_2 = ax2.get_legend_handles_labels()
ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='lower right')

plt.title('Зависимость точности и ошибки от степени полинома\n(Целевая переменная: Y2 Холодильная нагрузка)', fontsize=14)
plt.tight_layout()
plt.show()


best_degree = degrees[np.argmax(test_scores)]
print(f"\nОптимальная степень полинома для максимизации R² на тестовой выборке: {best_degree}")
print(f"Лучший R² на тесте: {max(test_scores):.4f}")