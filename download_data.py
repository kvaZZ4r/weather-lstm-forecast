import openmeteo_requests
import requests
import pandas as pd
from datetime import datetime, timedelta

# Настройка клиента Open-Meteo
client = openmeteo_requests.Client()

# Координаты Ростова-на-Дону
latitude = 47.222
longitude = 39.720

# Период: с 1 января 2020 по 31 декабря 2024
start_date = "2020-01-01"
end_date = "2024-12-31"

# Параметры запроса
params = {
    "latitude": latitude,
    "longitude": longitude,
    "start_date": start_date,
    "end_date": end_date,
    "hourly": "temperature_2m",          # температура на высоте 2 м
    "timezone": "Europe/Moscow"
}

print("Скачивание данных о погоде в Ростове-на-Дону...")
print(f"Период: {start_date} - {end_date}")

# Выполняем запрос
response = client.weather_api("https://archive-api.open-meteo.com/v1/archive", params=params)

# Извлекаем данные
hourly = response[0].Hourly()
hourly_data = {"date": pd.date_range(
    start=pd.to_datetime(hourly.Time(), unit="s", utc=False),
    periods=len(hourly.Variables(0).ValuesAsNumpy()),
    freq="h"
), "temperature": hourly.Variables(0).ValuesAsNumpy()}

# Создаем DataFrame
df = pd.DataFrame(data=hourly_data)

# Сохраняем в CSV
df.to_csv("weather_rostov.csv", index=False)

print(f"Сохранено {len(df)} записей в файл weather_rostov.csv")
print("Первые 5 строк:")
print(df.head())