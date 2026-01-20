import gradio as gr
import pandas as pd
import pickle
import numpy as np

# Load the Model
with open("model/loan_approval_pipeline.pkl", "rb") as f:
    model = pickle.load(f)

# Prediction Function
def predict_loan(
    gender, 
    married, 
    dependents, 
    education, 
    self_employed, 
    loan_amount, 
    loan_term, 
    credit_history, 
    property_area,
    applicant_income,
    coapplicant_income
):
    
    # Preprocessing Inputs (Replicating Logic from Training)
    # Feature Engineering: Total Income
    total_income = applicant_income + coapplicant_income
    
    # Log Transformation (Must match training exactly)
    loan_amount_log = np.log(loan_amount + 1)
    total_income_log = np.log(total_income + 1)
    
    # Create DataFrame
    input_data = pd.DataFrame([{
        'Gender': gender,
        'Married': married,
        'Dependents': dependents,
        'Education': education,
        'Self_Employed': self_employed,
        'LoanAmount_Log': loan_amount_log,
        'Loan_Amount_Term': loan_term,
        'Credit_History': float(credit_history),
        'Property_Area': property_area,
        'Total_Income_Log': total_income_log
    }])
    
    # Make Prediction
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    # Return Result
    if prediction == 1:
        return f"✅ Loan Approved! (Confidence: {probability:.2%})"
    else:
        return f"❌ Loan Rejected. (Risk Score: {1-probability:.2%})"

# The Interface
app = gr.Interface(
    fn=predict_loan,
    inputs=[
        gr.Radio(["Male", "Female"], label="Gender"),
        gr.Radio(["Yes", "No"], label="Married"),
        gr.Radio(["0", "1", "2", "3+"], label="Dependents"),
        gr.Radio(["Graduate", "Not Graduate"], label="Education"),
        gr.Radio(["Yes", "No"], label="Self Employed"),
        gr.Number(label="Loan Amount (in Thousands)", value=150),
        gr.Slider(12, 480, step=12, label="Loan Term (Months)", value=360),
        gr.Radio(["1.0", "0.0"], label="Credit History (1=Good, 0=Bad)"),
        gr.Radio(["Urban", "Semiurban", "Rural"], label="Property Area"),
        gr.Number(label="Applicant Income ($)", value=4000),
        gr.Number(label="Co-Applicant Income ($)", value=2000),
    ],
    outputs=gr.Text(label="Prediction Result"),
    title="🏦 Loan Approval Prediction System",
)

# launch
app.launch()