import pickle



pos_responder = {'device_type': '2', 'age_category': '2', 'attend_religious_service': '6', 
                 'birth_place': '1', 'census_division': '2', 'region': '1', 'edu_level': '2', 'edu_level2': '3', 
                 'gender': '2', 'hispanic': '2', 'ideology': '4', 'income_range': '1', 'income_tier': '1', 
                 'internet_use_freq': '2', 'marital_status': '6', 'metropolitan': '1', 'party_and_ideology': '4', 
                 'party_summary': '2', 'party': '2', 'race_combining': '1', 'race_ethnicity': '1', 'voter_registered': '2', 
                 'religion': '1', 'religion_christian_category': '1', 'locale': '1', 'volunteer': '2', 'years_in_us': '1', 
                 'survey_lang': '1'}

neg_responder = {'device_type': '2', 'age_category': '4', 'attend_religious_service': '2', 'birth_place': '99', 
                 'census_division': '9', 'region': '4', 'edu_level': '2', 'edu_level2': '4', 'gender': '2', 'hispanic': '2', 
                 'ideology': '99', 'income_range': '99', 'income_tier': '99', 'internet_use_freq': '5', 'marital_status': '5', 
                 'metropolitan': '1', 'party_and_ideology': '9', 'party_summary': '1', 'party': '1', 'race_combining': '1', 
                 'race_ethnicity': '1', 'voter_registered': '1', 'religion': '2', 'religion_christian_category': '2', 
                 'locale': '1', 'volunteer': '2', 'years_in_us': '99', 'survey_lang': '1'}

def load_pipleine(input_file):
    with open(input_file, "rb") as f_in:
        pipeline = pickle.load(f_in)
    return pipeline


pipeline = load_pipleine("model.bin")
print("negative result:", pipeline.predict_proba(neg_responder)[0,1])
print("positive result:", pipeline.predict_proba(pos_responder)[0,1])