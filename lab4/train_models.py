"""
Шаг 1: масштабирование признаков (StandardScaler).
Шаг 2: обучение двух моделей scikit-learn - Perceptron и MLPClassifier -
       по обучающей выборке на масштабированных признаках.

Использует функции из split_dataset.py (загрузка данных и разбиение
на train / validation / test).

Запуск:  python train_models.py [путь/к/letter-recognition.data]
"""
import os
import sys

import joblib
import numpy as np
from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from split_dataset import load_data, split_data

# Путь к данным: первый аргумент командной строки или файл рядом со скриптом
DATA = (sys.argv[1] if len(sys.argv) > 1 else
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "letter-recognition.data"))
SEED = 42

# ---------------------------------------------------------------- данные
X, y = load_data(DATA)
X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y, seed=SEED)
print(f"train={len(X_train)}  val={len(X_val)}  test={len(X_test)}")

# ---------------------------------------------------- 1. масштабирование
# Среднее и стандартное отклонение считаем ТОЛЬКО по обучающей выборке
# (fit), а затем применяем (transform) ко всем частям.
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

print("\nПосле масштабирования (обучающая выборка):")
print("  среднее по признакам  :", np.round(X_train_s.mean(axis=0), 3)[:4], "...")
print("  станд. откл. признаков:", np.round(X_train_s.std(axis=0), 3)[:4], "...")

# ------------------------------------------------------- 2. обучение
# Perceptron - однослойный линейный классификатор (one-vs-all для 26 классов)
perceptron = Perceptron(
    penalty=None,       # без регуляризации
    alpha=1e-4,
    max_iter=1000,
    tol=1e-3,
    shuffle=True,
    random_state=SEED,
)
perceptron.fit(X_train_s, y_train)

# MLPClassifier - многослойный перцептрон (2 скрытых слоя по 64 нейрона)
mlp = MLPClassifier(
    hidden_layer_sizes=(64, 64),
    activation="relu",
    solver="adam",
    alpha=1e-4,          # L2-регуляризация
    batch_size=200,
    learning_rate_init=1e-3,
    max_iter=500,
    random_state=SEED,
)
mlp.fit(X_train_s, y_train)
print(f"\nMLP: сошёлся за {mlp.n_iter_} эпох, итоговый loss = {mlp.loss_:.4f}")

# ---------------------------------------------------------- результаты
print("\nТочность (accuracy):")
print(f"{'модель':<12}{'train':>8}{'validation':>12}")
for name, model in [("Perceptron", perceptron), ("MLP", mlp)]:
    tr = accuracy_score(y_train, model.predict(X_train_s))
    va = accuracy_score(y_val, model.predict(X_val_s))
    print(f"{name:<12}{tr:>8.4f}{va:>12.4f}")

# Сохраняем масштабатор и обученные модели для следующих шагов
joblib.dump({"scaler": scaler, "perceptron": perceptron, "mlp": mlp}, "models.joblib")
print("\nМодели и scaler сохранены в models.joblib")