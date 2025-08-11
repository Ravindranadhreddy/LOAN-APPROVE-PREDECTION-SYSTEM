from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import joblib
import uvicorn

# Load the trained model and scaler
model = joblib.load("model.pkl")       # Trained machine learning model
scaler = joblib.load("scaler.pkl")     # StandardScaler used during training

# Initialize FastAPI
app = FastAPI(title="Loan Approval Prediction API",
              description="Predicts loan approval based on applicant details",
              version="1.0")

# Define the input schema using Pydantic
class LoanData(BaseModel):
    applicant_income: float
    education: float           # Encoded: 0 = Not Graduate, 1 = Graduate
    loan_amount: float
    credit_history: float      # 1.0 or 0.0
    marital_status: float      # Encoded: 0 = No, 1 = Yes

@app.get("/")
def home():
    return {"message": "Loan Approval Prediction API is running"}

@app.post("/predict")
def predict(data: LoanData):
    # Convert input to NumPy array
    features = np.array([[data.applicant_income,
                          data.education,
                          data.loan_amount,
                          data.credit_history,
                          data.marital_status]])
    
    # Scale features
    scaled_features = scaler.transform(features)
    
    # Predict using the trained model
    prediction = model.predict(scaled_features)[0]
    
    # Map prediction to label
    result = "Approved" if prediction == 1 else "Not Approved"
    
    return {
        "prediction": int(prediction),
        "result": result
    }

if __name__ == "__main__":
    # Run the API with uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
