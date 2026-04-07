import joblib
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

model = joblib.load('model-2.pkl')
scaler = joblib.load('scaler-2.pkl')

bank_app = FastAPI()

gender_list = ['male']
education_list = ['Bachelor', 'Doctorate', 'High School', 'Master']
ownership_list = ['OTHER', 'OWN', 'RENT']
loan_intent_list = ['EDUCATION', 'HOMEIMPROVEMENT', 'MEDICAL', 'PERSONAL', 'VENTURE']
previous_list  = ['Yes']

class BankShema(BaseModel):
    person_age: float
    person_gender: str
    person_education: str
    person_income: float
    person_emp_exp: int
    person_home_ownership: str
    loan_amnt: float
    loan_intent: str
    loan_int_rate: float
    loan_percent_income: float
    cb_person_cred_hist_length: float
    credit_score: int
    previous_loan_defaults_on_file: str


@bank_app.post('/predict/', response_model=dict)
async def chek_bank_account(bank:BankShema):
    bank_dict = bank.dict()

    person_gender = bank_dict.pop('person_gender')
    person_gender_1_0 = [
        1 if person_gender == i else 0 for i in gender_list
    ]

    person_education = bank_dict.pop('person_education')
    person_education1_0 = [
        1 if person_education == i else 0 for i in education_list
    ]

    home = bank_dict.pop('person_home_ownership')
    home_1_0 = [
        1 if home == i else 0 for i in ownership_list
    ]

    loan_intent = bank_dict.pop('loan_intent')
    loan_intent1_0 = [
        1 if loan_intent == i else 0 for i in loan_intent_list
    ]

    previous = bank_dict.pop('previous_loan_defaults_on_file')
    previous1_0 = [
        1 if previous == i else 0 for i in previous_list
    ]


    person_data = list(bank_dict.values()) + person_gender_1_0 + person_education1_0 + home_1_0 + loan_intent1_0 + previous1_0
    scaled_data = scaler.transform([person_data])
    pred = model.predict(scaled_data)[0]
    final_pred =  'Approved' if pred  == 1 else 'Rejected'
    return {'answer': final_pred}





if __name__ == '__main__':
    uvicorn.run(bank_app, host='127.0.0.1', port=8001)