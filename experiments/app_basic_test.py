from fastapi import FastAPI
import pandas as pd
import joblib

model=joblib.load('models/customer_response_model.pkl')

app = FastAPI( title="Customer Campaign Response API")

@app.get('/')
def home():
    return {"message": "ML API is running"}

@app.post('/predict')

def predict(data:dict):
    df=pd.DataFrame([data])
    
    prob=model.predict_proba(df)[:,1][0]
    threshold=0.2
    decision=int(prob>=threshold)
    
    return {
        'probability':prob,
        'prediction':decision
    }

    