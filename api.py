from fastapi import FastAPI
import pandas as pd
import joblib
from schemas import CustomerData
from typing import List

app=FastAPI(title= "Customer Campaign Response API")
import os
model = joblib.load(os.path.join(os.path.dirname(__file__), 'models', 'customer_response_model.pkl'))

@app.get('/')
def home():
    return {"message": "ML API is running"}

@app.post('/predict')
def predict(data: CustomerData):
    df=pd.DataFrame([data.dict()])
    
    prob = model.predict_proba(df)[:, 1][0]
    print("Incoming data:", data)
    print("Predicted probability:", prob)

    
    threshold = 0.2
    decision = int(prob >= threshold)

    return {
        "probability": prob,
        "prediction": decision
    }
    
    
@app.post('/predict_batch')  
def batch_predict(data:List[CustomerData]):
    df=pd.DataFrame([d.dict() for d in data])
    
    prob = model.predict_proba(df)[:, 1]
    print("Incoming data:", data)
    print("Predicted probability:", prob)

    
    threshold = 0.2
    decision = (prob >= threshold).astype(int )

    return {
        "probability": prob.tolist(),
        "prediction": decision.tolist()
    }