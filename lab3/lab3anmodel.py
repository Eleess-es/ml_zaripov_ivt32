import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge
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
y = df['Y1'] # Тепловая нагрузка

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


alphas = np.logspace(-4, 5, 100)

train_r2_scores = []
test_r2_scores = []


POLY_DEGREE = 4 

for alpha in alphas:
    
    model = make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=POLY_DEGREE),
        Ridge(alpha=alpha, random_state=42)
    )
    
    model.fit(X_train, y_train)
    
    train_r2_scores.append(r2_score(y_train, model.predict(X_train)))
    test_r2_scores.append(r2_score(y_test, model.predict(X_test)))


plt.figure(figsize=(12, 6))

plt.plot(alphas, train_r2_scores, label='Точность на обучающей выборке (Train R²)', color='blue', linewidth=2)
plt.plot(alphas, test_r2_scores, label='Точность на тестовой выборке (Test R²)', color='red', linewidth=2)

plt.xscale('log') 
plt.xlabel('Коэффициент регуляризации (alpha) [логарифмическая шкала]', fontsize=12)
plt.ylabel('Точность модели (R²)', fontsize=12)
plt.title(f'Влияние регуляризации Ridge на полиномиальную регрессию (степень {POLY_DEGREE})\n(495 признаков из 8 исходных)', fontsize=14)
plt.grid(True, which="both", ls="--", alpha=0.6)
plt.legend(fontsize=11)

best_alpha_idx = np.argmax(test_r2_scores)
best_alpha = alphas[best_alpha_idx]
best_test_r2 = test_r2_scores[best_alpha_idx]
best_train_r2 = train_r2_scores[best_alpha_idx]

plt.scatter([best_alpha], [best_test_r2], color='green', zorder=5, s=100, 
            label=f'Оптимальный alpha = {best_alpha:.2f}\nTest R² = {best_test_r2:.4f}')

plt.axvspan(1e-4, 1e-1, color='red', alpha=0.1, label='Зона переобучения (Overfitting)')
plt.axvspan(1e1, 1e5, color='blue', alpha=0.1, label='Зона недообучения (Underfitting)')

plt.tight_layout()
plt.show()


print("\n" + "="*70)
print(f"РЕЗУЛЬТАТЫ ДЛЯ ПОЛИНОМА {POLY_DEGREE}-й СТЕПЕНИ (495 признаков)")
print("="*70)
print(f"Оптимальный параметр регуляризации: alpha = {best_alpha:.4f}")
print(f"R² на обучающей выборке: {best_train_r2:.4f}")
print(f"R² на тестовой выборке:  {best_test_r2:.4f}")
print(f"Разрыв (Train - Test):   {best_train_r2 - best_test_r2:.4f}")

print("\n--- Как читать график ---")
print("1. ПРАВАЯ ЧАСТЬ (alpha < 0.1): Переобучение. Синяя линия (Train) стремится к 1.0, ")
print("   а красная (Test) резко падает. Модель имеет 495 признаков и просто 'запоминает'")
print("   обучающие данные вместе с шумом, теряя способность обобщать.")
print("2. ЛЕВАЯ ЧАСТЬ (alpha > 100): Недообучение. Штраф за веса настолько велик, что")
print("   все коэффициенты модели стремятся к нулю. Модель становится слишком простой.")
print("3. ОПТИМУМ (зеленая точка): Баланс. Регуляризация 'сжимает' лишние веса, оставляя")
print("   только значимые закономерности. Разрыв между Train и Test минимален.")