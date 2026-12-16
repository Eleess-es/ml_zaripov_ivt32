import pandas as pd
import numpy as np
from matplotlib import pyplot as plt

# Чтение данных
data = pd.read_csv('titanic_train.csv', index_col='PassengerId')

print("1. Количество мужчин и женщин:")
print(data['Sex'].value_counts())

print("\n2. Распределение по классам:")
print(data['Pclass'].value_counts().sort_index())
print("\nРаспределение по классам для мужчин:")
print(data[data['Sex'] == 'male']['Pclass'].value_counts().sort_index())
print("\nРаспределение по классам для женщин:")
print(data[data['Sex'] == 'female']['Pclass'].value_counts().sort_index())
print(f"\nВсего во 2-м классе: {len(data[data['Pclass'] == 2])}")
print(f"Мужчин во 2-м классе: {len(data[(data['Pclass'] == 2) & (data['Sex'] == 'male')])}")

print("\n3. Статистика Fare:")
print(f"Медиана: {data['Fare'].median():.2f}")
print(f"Стандартное отклонение: {data['Fare'].std():.2f}")

print("\n4. Средний возраст:")
print(f"Выжившие: {data[data['Survived'] == 1]['Age'].mean():.2f}")
print(f"Погибшие: {data[data['Survived'] == 0]['Age'].mean():.2f}")

print("\n5. Выживаемость по возрасту:")
young = data[data['Age'] < 30]
old = data[data['Age'] > 60]
young_survival = young['Survived'].mean() * 100
old_survival = old['Survived'].mean() * 100
print(f"Молодые (<30): {young_survival:.1f}%")
print(f"Пожилые (>60): {old_survival:.1f}%")

print("\n6. Выживаемость по полу:")
male_survival = data[data['Sex'] == 'male']['Survived'].mean() * 100
female_survival = data[data['Sex'] == 'female']['Survived'].mean() * 100
print(f"Мужчины: {male_survival:.1f}%")
print(f"Женщины: {female_survival:.1f}%")

print("\n7. Популярные имена среди мужчин:")
male_data = data[data['Sex'] == 'male']
names = male_data['Name'].apply(lambda x: x.split(',')[1].split('.')[1].strip().split()[0])
print(names.value_counts().head(5))

print("\n8. Средний возраст по классам и полу:")
print(data.groupby(['Pclass', 'Sex'])['Age'].mean().round(1))
print("\nОбщий средний возраст по классам:")
print(data.groupby('Pclass')['Age'].mean().round(1))