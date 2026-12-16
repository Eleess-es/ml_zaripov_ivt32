import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


n = 500  

x1 = np.linspace(-2, 2, n)  
x2 = np.linspace(-3, 3, n)  

X1, X2 = np.meshgrid(x1, x2)

Y = X1**6 + X2**2 + X1**3 + 4*X2 + 5

df = pd.DataFrame({
    'x1': X1.flatten(),
    'x2': X2.flatten(),
    'y': Y.flatten()
})

df.to_csv('data.csv', index=False)
print("Файл data.csv создан!")
print(f"Всего строк: {len(df)}\n")


df = pd.read_csv('data.csv')

x2_const = df['x2'].median()
mask1 = np.isclose(df['x2'], x2_const, atol=0.1)
df_x2_const = df[mask1]

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.plot(df_x2_const['x1'], df_x2_const['y'], 'b-', linewidth=2, label='y(x1)')
plt.scatter(df_x2_const['x1'], df_x2_const['y'], c='red', s=10, alpha=0.5)
plt.xlabel('x1')
plt.ylabel('y')
plt.title(f'График y(x1) при x2 = {x2_const:.2f}')
plt.grid(True)
plt.legend()

x1_const = df['x1'].median()
mask2 = np.isclose(df['x1'], x1_const, atol=0.1)
df_x1_const = df[mask2]

plt.subplot(1, 2, 2)
plt.plot(df_x1_const['x2'], df_x1_const['y'], 'g-', linewidth=2, label='y(x2)')
plt.scatter(df_x1_const['x2'], df_x1_const['y'], c='orange', s=10, alpha=0.5)
plt.xlabel('x2')
plt.ylabel('y')
plt.title(f'График y(x2) при x1 = {x1_const:.2f}')
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()


print("\n" + "="*50)
print("СТАТИСТИКА ПО СТОЛБЦАМ:")
print("="*50)
for col in ['x1', 'x2', 'y']:
    print(f"\n{col}:")
    print(f"  Среднее:  {df[col].mean():.4f}")
    print(f"  Минимум:  {df[col].min():.4f}")
    print(f"  Максимум: {df[col].max():.4f}")


x1_mean = df['x1'].mean()
x2_mean = df['x2'].mean()

df_filtered = df[(df['x1'] < x1_mean) | (df['x2'] < x2_mean)]
df_filtered.to_csv('filtered_data.csv', index=False)

print("\n" + "="*50)
print("ФИЛЬТРАЦИЯ:")
print("="*50)
print(f"Среднее x1: {x1_mean:.4f}")
print(f"Среднее x2: {x2_mean:.4f}")
print(f"Строк в исходном файле: {len(df)}")
print(f"Строк после фильтрации: {len(df_filtered)}")
print("Файл filtered_data.csv сохранен!")


fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')


x1_unique = np.sort(df['x1'].unique())
x2_unique = np.sort(df['x2'].unique())
X1_grid, X2_grid = np.meshgrid(x1_unique, x2_unique)

Y_grid = X1_grid**6 + X2_grid**2 + X1_grid**3 + 4*X2_grid + 5

surf = ax.plot_surface(X1_grid, X2_grid, Y_grid, 
                       cmap='viridis', 
                       edgecolor='none',
                       alpha=0.8)

ax.set_xlabel('x1', fontsize=12)
ax.set_ylabel('x2', fontsize=12)
ax.set_zlabel('y', fontsize=12)
ax.set_title('3D график функции y = x₁⁶ + x₂² + x₁³ + 4x₂ + 5', fontsize=14)

fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5)

plt.show()