"""
Разделение выборки Letter Recognition (UCI) на обучающую, валидационную и
тестовую части (training / validation / test) + проверка на Perceptron
и MLPClassifier из scikit-learn.

Набор данных НЕ содержит готового разделения: в letter-recognition.names
лишь рекомендовано "обучаться на первых 16000, тестировать на остальных 4000",
но это не оформлено отдельными файлами и валидационной части нет.
Поэтому делим выборку сами.

Запуск:
    python split_dataset.py
    python split_dataset.py --data letter-recognition.data --train 0.6 --val 0.2 --test 0.2 --seed 42
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

COLUMNS = ["lettr", "x-box", "y-box", "width", "high", "onpix", "x-bar",
           "y-bar", "x2bar", "y2bar", "xybar", "x2ybr", "xy2br",
           "x-ege", "xegvy", "y-ege", "yegvx"]


def load_data(path):
    """Читает .data (CSV без заголовка): 1-й столбец - буква, далее 16 признаков."""
    df = pd.read_csv(path, header=None, names=COLUMNS)
    X = df.drop(columns="lettr").to_numpy(dtype=float)
    y = df["lettr"].to_numpy()
    return X, y


def split_data(X, y, train=0.6, val=0.2, test=0.2, seed=42):
    """
    Стратифицированное (сохраняется доля каждой буквы) случайное разбиение
    на train / validation / test.
    """
    if not np.isclose(train + val + test, 1.0):
        raise ValueError("Доли train, val и test должны в сумме давать 1")

    # 1) отделяем тестовую часть
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=test, stratify=y, random_state=seed, shuffle=True)

    # 2) из оставшегося отделяем валидационную часть
    val_share = val / (train + val)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=val_share, stratify=y_tmp,
        random_state=seed, shuffle=True)

    return X_train, X_val, X_test, y_train, y_val, y_test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "letter-recognition.data"))
    ap.add_argument("--train", type=float, default=0.6)
    ap.add_argument("--val", type=float, default=0.2)
    ap.add_argument("--test", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    X, y = load_data(args.data)
    print(f"Всего объектов: {len(X)}, признаков: {X.shape[1]}, классов: {len(np.unique(y))}")

    X_tr, X_va, X_te, y_tr, y_va, y_te = split_data(
        X, y, args.train, args.val, args.test, args.seed)
    print(f"train: {len(X_tr)} | validation: {len(X_va)} | test: {len(X_te)}")

    # Сохраняем выборки в файлы, чтобы разбиение было воспроизводимым
    for name, Xs, ys in [("train", X_tr, y_tr), ("val", X_va, y_va), ("test", X_te, y_te)]:
        out = pd.DataFrame(Xs.astype(int), columns=COLUMNS[1:])
        out.insert(0, "lettr", ys)
        out.to_csv(f"letter_{name}.csv", index=False)

    # Масштабирование: параметры считаем ТОЛЬКО по обучающей выборке
    scaler = StandardScaler().fit(X_tr)
    X_tr_s, X_va_s, X_te_s = (scaler.transform(a) for a in (X_tr, X_va, X_te))

    # --- Perceptron ---------------------------------------------------------
    perc = Perceptron(max_iter=1000, tol=1e-3, random_state=args.seed)
    perc.fit(X_tr_s, y_tr)
    print("\nPerceptron")
    print(f"  accuracy train: {accuracy_score(y_tr, perc.predict(X_tr_s)):.4f}")
    print(f"  accuracy val:   {accuracy_score(y_va, perc.predict(X_va_s)):.4f}")

    # --- MLPClassifier: подбор архитектуры по валидационной выборке ----------
    best_model, best_acc, best_arch = None, -1.0, None
    for arch in [(32,), (64,), (128,), (64, 64), (128, 64)]:
        mlp = MLPClassifier(hidden_layer_sizes=arch, max_iter=300,
                            early_stopping=False, random_state=args.seed)
        mlp.fit(X_tr_s, y_tr)
        acc = accuracy_score(y_va, mlp.predict(X_va_s))
        print(f"MLP {str(arch):<10} acc train: "
              f"{accuracy_score(y_tr, mlp.predict(X_tr_s)):.4f}  acc val: {acc:.4f}")
        if acc > best_acc:
            best_model, best_acc, best_arch = mlp, acc, arch

    # --- Финальная оценка на тесте (один раз, после выбора модели) ----------
    print(f"\nЛучшая архитектура MLP по validation: {best_arch}")
    print(f"Test accuracy, Perceptron: {accuracy_score(y_te, perc.predict(X_te_s)):.4f}")
    print(f"Test accuracy, MLP:        {accuracy_score(y_te, best_model.predict(X_te_s)):.4f}")


if __name__ == "__main__":
    main()