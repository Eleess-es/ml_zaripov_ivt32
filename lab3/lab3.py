import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression


df = pd.read_excel("k.xlsx", sheet_name="file1")

x = df[["X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8"]].values
y = df[["Y1", "Y2"]].values


regressor = LinearRegression().fit(x, y)

n = len(x)
print(f"Всего объектов: {n}")

np.random.seed(42)                 
indices = np.arange(n)            
np.random.shuffle(indices)         

test_size = 0.2
n_test = int(round(n * test_size))
n_train = n - n_test

train_idx = indices[:n_train]
test_idx  = indices[n_train:]

x_train, x_test = x[train_idx], x[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

print(f"Обучающая выборка: {len(x_train)} объектов")
print(f"Тестовая выборка:  {len(x_test)} объектов")

train_df = df.iloc[train_idx].reset_index(drop=True)
test_df  = df.iloc[test_idx].reset_index(drop=True)

train_df.to_csv("train.csv", index=False)
test_df.to_csv("test.csv",  index=False)
print("Файлы train.csv и test.csv сохранены.")