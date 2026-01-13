
import pickle
from typing import Literal
from pydantic import BaseModel, Field
from typing import Dict, Any

from fastapi import FastAPI
import uvicorn


# example tests
pos_json = {"device_type": "2", "age_category": "2", "attend_religious_service": "6", "birth_place": "1", "census_division": "2", "region": "1", "edu_level": "2", "edu_level2": "3", "gender": "2", "hispanic": "2", "ideology": "4", "income_range": "1", "income_tier": "1", "internet_use_freq": "2", "marital_status": "6", "metropolitan": "1", "party_and_ideology": "4", "party_summary": "2", "party": "2", "race_combining": "1", "race_ethnicity": "1", "voter_registered": "2", "religion": "1", "religion_christian_category": "1", "locale": "1", "volunteer": "2", "years_in_us": "1", "survey_lang": "1"}
neg_json = {"device_type": "2", "age_category": "4", "attend_religious_service": "2", "birth_place": "99", "census_division": "9", "region": "4", "edu_level": "2", "edu_level2": "4", "gender": "2", "hispanic": "2", "ideology": "99", "income_range": "99", "income_tier": "99", "internet_use_freq": "5", "marital_status": "5", "metropolitan": "1", "party_and_ideology": "9", "party_summary": "1", "party": "1", "race_combining": "1", "race_ethnicity": "1", "voter_registered": "1", "religion": "2", "religion_christian_category": "2", "locale": "1", "volunteer": "2", "years_in_us": "99", "survey_lang": "1"}

class Responder(BaseModel):
    device_type: str = '2'
    age_category: str = '2'
    attend_religious_service: str = '6'
    birth_place: str = '1'
    census_division: str = '2'
    region: str = '1'
    edu_level: str = '2'
    edu_level2: str = '3'
    gender: str = '2'
    hispanic: str = '2'
    ideology: str = '4'
    income_range: str = '1'
    income_tier: str = '1'
    internet_use_freq: str = '2'
    marital_status: str = '6'
    metropolitan: str = '1'
    party_and_ideology: str = '4'
    party_summary: str = '2'
    party: str = '2'
    race_combining: str = '1'
    race_ethnicity: str = '1'
    voter_registered: str = '2'
    religion: str = '1'
    religion_christian_category: str = '1'
    locale: str = '1'
    volunteer: str = '2'
    years_in_us: str = '1'
    survey_lang: str = '1'

class PredictResponse(BaseModel):
    social_median_for_news_user_probability: float
    social_median_for_news_user: bool


app = FastAPI(title="social-media-news-reader-prediction")

with open('model.bin', 'rb') as f_in:
    pipeline = pickle.load(f_in)


def predict_single(responder):
    result = pipeline.predict_proba(responder)[0, 1]
    return float(result)


@app.post("/predict")
def predict(responder: Responder) -> PredictResponse:
    prob = predict_single(responder.model_dump())

    return PredictResponse(
        social_median_for_news_user_probability=prob,
        social_median_for_news_user=prob >= 0.5
    )

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=9696)