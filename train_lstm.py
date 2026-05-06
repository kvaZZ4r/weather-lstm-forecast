import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import joblib

# 1. Загрузка данных
print("Загрузка данных...")
df = pd.read_csv("weather_rostov.csv")
temperature = df["temperature"].values

print(f"Загружено {len(temperature)} часовых записей")

# 2. Нормализация в диапазон [0, 1]
scaler = MinMaxScaler(feature_range=(0, 1))
temperature_norm = scaler.fit_transform(temperature.reshape(-1, 1))

# Параметры окна
LOOKBACK = 24  # используем 24 предыдущих часа для прогноза следующего часа

# 3. Создание последовательностей (скользящее окно)
X, y = [], []
for i in range(len(temperature_norm) - LOOKBACK):
    X.append(temperature_norm[i:i+LOOKBACK])
    y.append(temperature_norm[i+LOOKBACK])

X = np.array(X)
y = np.array(y)

print(f"Форма X: {X.shape}")  # (количество примеров, 24, 1)
print(f"Форма y: {y.shape}")  # (количество примеров, 1)

# 4. Разделение на обучающую (80%) и тестовую (20%) выборки
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

print(f"Обучающая выборка: {len(X_train)} примеров")
print(f"Тестовая выборка: {len(X_test)} примеров")

# 5. Создание LSTM-модели
model = Sequential()
model.add(LSTM(units=50, return_sequences=True, input_shape=(LOOKBACK, 1)))
model.add(Dropout(0.2))
model.add(LSTM(units=50, return_sequences=False))
model.add(Dropout(0.2))
model.add(Dense(units=1))

model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mae'])
model.summary()

# 6. Обучение с ранней остановкой
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

print("Начало обучения LSTM...")
history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_split=0.1,
    callbacks=[early_stop],
    verbose=1
)

# 7. Сохранение модели и scaler
model.save("lstm_weather_model.h5")
joblib.dump(scaler, "scaler.save")
print("Модель сохранена в lstm_weather_model.h5")
print("Scaler сохранен в scaler.save")

# 8. График обучения (потери)
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Обучающая ошибка (loss)')
plt.plot(history.history['val_loss'], label='Валидационная ошибка (val_loss)')
plt.title('График потерь в процессе обучения')
plt.xlabel('Эпоха')
plt.ylabel('MSE')
plt.legend()
plt.grid(True)

# 9. Прогноз на тестовой выборке и расчет ошибок
print("Вычисление прогноза на тестовой выборке...")
predictions_norm = model.predict(X_test)
predictions = scaler.inverse_transform(predictions_norm)
y_test_actual = scaler.inverse_transform(y_test)

# Метрики качества
mae = np.mean(np.abs(y_test_actual - predictions))
rmse = np.sqrt(np.mean((y_test_actual - predictions)**2))
print(f"\nРезультаты на тестовой выборке:")
print(f"MAE (средняя абсолютная ошибка): {mae:.2f}°C")
print(f"RMSE (корень из среднеквадратичной ошибки): {rmse:.2f}°C")

# Процентное улучшение относительно наивного прогноза (завтра=сегодня)
naive_predictions = y_test_actual[:-1]
naive_mae = np.mean(np.abs(y_test_actual[1:] - naive_predictions))
if naive_mae > 0:
    improvement = (1 - mae/naive_mae) * 100
    print(f"Наивный прогноз MAE: {naive_mae:.2f}°C")
    print(f"Улучшение LSTM относительно наивного: {improvement:.1f}%")

# 10. График прогноза vs реальности (первые 200 часов тестовой выборки)
plt.subplot(1, 2, 2)
plt.plot(y_test_actual[:200], label='Реальная температура', color='blue')
plt.plot(predictions[:200], label='Прогноз LSTM', color='red', linestyle='--')
plt.title('Прогноз LSTM vs Реальная температура (тестовая выборка)')
plt.xlabel('Часы (с начала тестовой выборки)')
plt.ylabel('Температура (°C)')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("training_results.png", dpi=150)
print("Графики сохранены в training_results.png")
plt.show()