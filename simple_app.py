import joblib
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse

app = FastAPI()

model = None
scaler = None

@app.on_event("startup")
async def load_model():
    global model, scaler
    model = tf.keras.models.load_model("lstm_weather_model.h5")
    scaler = joblib.load("scaler.save")
    print("✅ Модель и Scaler загружены!")

HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>Прогноз температуры LSTM</title>
    <style>
        body {{ font-family: Arial; text-align: center; margin: 50px; }}
        textarea {{ width: 500px; height: 120px; margin: 10px; font-family: monospace; }}
        button {{ padding: 12px 24px; font-size: 16px; background-color: #007bff; color: white; border: none; border-radius: 5px; cursor: pointer; }}
        .result {{ margin-top: 30px; padding: 20px; background: #e9ecef; border-radius: 8px; display: inline-block; width: 300px; }}
        .error {{ color: #721c24; background-color: #f8d7da; }}
    </style>
</head>
<body>
    <h1>🌡️ Прогноз температуры на следующий час (LSTM)</h1>
    <p>Введите <strong>24 значения температуры</strong> (в °C) через запятую:</p>
    <form action="/predict" method="post">
        <textarea name="values" placeholder="Пример: 12.5, 12.3, 12.0, ... (24 числа)"></textarea><br>
        <button type="submit">📈 Получить прогноз</button>
    </form>
    {result_html}
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
async def home():
    return HTML_PAGE.format(result_html="")

@app.post("/predict", response_class=HTMLResponse)
async def predict(values: str = Form(...)):
    try:
        temp_list = [float(x.strip()) for x in values.split(',')]
        
        if len(temp_list) != 24:
            result_html = f'<div class="result error"><h3>⚠️ Ошибка</h3><p>Нужно 24 значения, получено {len(temp_list)}</p></div>'
            return HTML_PAGE.format(result_html=result_html)
        
        input_array = np.array(temp_list).reshape(-1, 1)
        input_norm = scaler.transform(input_array)
        input_lstm = input_norm.reshape(1, 24, 1)
        
        pred_norm = model.predict(input_lstm)
        pred_celsius = scaler.inverse_transform(pred_norm.reshape(1, -1))
        result = round(float(pred_celsius[0][0]), 2)
        
        result_html = f'<div class="result"><h2>Прогноз LSTM:</h2><p style="font-size: 32px; font-weight: bold;">{result} °C</p></div>'
        return HTML_PAGE.format(result_html=result_html)
        
    except Exception as e:
        result_html = f'<div class="result error"><h3>⚠️ Ошибка</h3><p>{str(e)}</p></div>'
        return HTML_PAGE.format(result_html=result_html)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8001)