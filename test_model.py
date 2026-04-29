import pandas as pd 
import joblib

model = joblib.load('models/customer_response_model.pkl')

new_customer = {
    'Income': 60000,
    'Age': 35,
    'Tenure': 4,
    'NumWebPurchases': 5,
    'NumCatalogPurchases': 2,
    'NumStorePurchases': 3,
    'Education': 'Graduation',
    'Marital_Status': 'Married'
}

X_new=pd.DataFrame([new_customer])

prediction=model.predict(X_new)
print('prediction: ',prediction[0])

probability=model.predict_proba(X_new)[:,1]
print("Probability of response:", probability[0])

# got this threshold from youden's j from notebook
THRESHOLD = 0.21

final_prediction = (probability >= THRESHOLD).astype(int)
print("Final decision:", final_prediction[0])