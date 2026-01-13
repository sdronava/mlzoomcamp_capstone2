#!/usr/bin/env python
# coding: utf-8

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction import DictVectorizer
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier
import pickle

'''
From EDA and Model Evaluations, the final model chosen was xgboost with the following parameters:
xgb_params = {
    'eta': 0.2, 
    'max_depth': 3,
    'min_child_weight': 1,

    'objective': 'binary:logistic',
    'eval_metric': 'auc',

    'nthread': 8,
    'seed': 1,
    'verbosity': 1,
}
xgb_model = xgb.train(xgb_params, dtrain, num_boost_round=115)
'''

def build_variable_map_from_codebook(df, columns, unknown_value=99):
    """
    Build a map from variable -> {description, values} from a DataFrame.

    Parameters:
    - df: pandas DataFrame with columns ['variable', 'variable_label', 'values', 'value_label']
    - unknown_value: numeric value representing 'refused/unknown' (default=99)

    Returns:
    - dict: variable -> {'description': str, 'values': {value_label: value or None}}
    """
    variable_map = {}

    for var, group in df.groupby("variable"):
        if var in columns:
            description = group["variable_label"].iloc[0]

            # Build enum dictionary; map unknown_value to None
            values = {
                row.value_labels: (row.values if row.values != unknown_value else None)
                for row in group.itertuples()
            }

            variable_map[var] = {
                "description": description,
                "values": values
            }
    return variable_map

#Manaually constructed column name map of 42 columns.
# This initial column name map is exactly the columns in dataset_initial_columns
initial_column_name_map = {
    "DEVICE_TYPE_W144": "device_type",
    "F_AGECAT": "age_category",
    "F_ATTENDPER": "attend_religious_service",
    "F_BIRTHPLACE": "birth_place",
    "F_CDIVISION": "census_division",
    "F_CREGION": "region",
    "F_EDUCCAT": "edu_level",
    "F_EDUCCAT2": "edu_level2",
    "F_GENDER": "gender",
    "F_HISP": "hispanic",
    "F_IDEO": "ideology",
    "F_INC_SDT1": "income_range",
    "F_INC_TIER2": "income_tier",
    "F_INTFREQ": "internet_use_freq",
    "F_MARITAL": "marital_status",
    "F_METRO": "metropolitan",
    "F_PARTYLN_FINAL": "party_line",
    "F_PARTYSUMIDEO_FINAL": "party_and_ideology",
    "F_PARTYSUM_FINAL": "party_summary",
    "F_PARTY_FINAL": "party",
    "F_RACECMB": "race_combining",
    "F_RACETHNMOD": "race_ethnicity",
    "F_REG": "voter_registered",
    "F_RELIG": "religion",
    "F_RELIGCAT1": "religion_christian_category",
    "F_USR_SELFID": "locale",
    "F_VOLSUM": "volunteer",
    "F_YEARSINUS_RECODE": "years_in_us",
    "LANG_W144": "survey_lang",
    "SOCIALNEWS2_a_W144": "fb_for_news",
    "SOCIALNEWS2_c_W144": "x_for_news",
    "SOCIALNEWS2_d_W144": "ig_for_news",
    "SOCIALNEWS2_i_W144": "tt_for_news",
    "QKEY": "qkey"
}

def prepare_codebook():
    #Original column names in codebook ['Variable', 'Variable_Label', 'Values', 'Value_Labels']
    dfcbxl = pd.read_excel("raw/ATP W144 Codebook.xlsx", sheet_name="Codebook")
    dfcbxl["Variable_Label"] = dfcbxl["Variable_Label"].ffill()
    dfcbxl.to_csv("codebook.csv", index=False)
    df = pd.read_csv('codebook.csv')
    df.columns = df.columns.str.lower().str.replace(' ', '_')
    all_cols = list(df['variable'].unique())

    #Codebook Column Sets
    irrelevant_and_duplicate = [
               'INTERVIEW_START_W144', 
               'INTERVIEW_END_W144', 
               'DOV_ASKFB_W144', 
               'DOV_ASKIG_W144', 
               'F_BORN', 
               'F_HISP_ORIGIN', 
               'WEIGHT_W144', 
               'WEIGHT_W144_FB', 
               'WEIGHT_W144_IG', 
               'WEIGHT_W144_XT', 
               'WEIGHT_W144_TT',
               'XRAND_FB_IG_W144',
                "SMUSE2_a_W144",
                "SMUSE2_c_W144", 
                "SMUSE2_d_W144",
                "SMUSE2_i_W144",
                "SMUSE_a_W144",
                "SMUSE_c_W144",
                "SMUSE_d_W144",
                "SMUSE_i_W144",
                "DOV_USE4_W144"
    ]

    #Build a list of attributes that will be used from the dataset.
    initial_dataset_columns = list(set(all_cols) - set(irrelevant_and_duplicate))
    fb = [x for x in initial_dataset_columns if x.lower().startswith("fb")]
    x = [y for y in initial_dataset_columns if y.lower().startswith("x")]
    ig = [y for y in initial_dataset_columns if y.lower().startswith("ig")]
    tt = [y for y in initial_dataset_columns if y.lower().startswith("tt")]
    initial_dataset_columns = list(set(initial_dataset_columns) - set(fb) - set(x) - set(ig) - set(tt))
    #print(initial_dataset_columns)

    initial_variable_map = build_variable_map_from_codebook(df, initial_dataset_columns)
    df = df[df['variable'].isin(initial_dataset_columns)]

    #More an assert
    #Sanity test to ensure no column name mismatches.
    for col in initial_dataset_columns:
        if not col in initial_column_name_map:
            print(f"MISMATCH IN COLUMN NAMES: {col}")

    return df, initial_variable_map

def prepare_codebook_and_data_frames():
    codebookdf, initial_variable_map  = prepare_codebook()
    df = pd.read_csv('data.csv')
    columns = list(initial_column_name_map.keys())
    df = df.reindex(columns=columns)

    #Add Derived Columns
    sm_news_user_cols = [
        "SOCIALNEWS2_a_W144",
        "SOCIALNEWS2_c_W144",
        "SOCIALNEWS2_d_W144",
        "SOCIALNEWS2_i_W144",
    ]

    df["sm_news_user"] = (df[sm_news_user_cols] == 1.0).any(axis=1)

    #Remove redundant columns.
    temp = sm_news_user_cols
    df = df.drop(columns=temp)

    #Create final variable map and codebookdf
    column_name_map =  {k: v for k, v in initial_column_name_map.items() if k not in temp}
    codebookdf = codebookdf[~codebookdf['variable'].isin(temp)]

    #create a dictionary of new name and code book data as value.
    codebook_map = {column_name_map[k]: initial_variable_map[k] for k, v in initial_variable_map.items() if k in column_name_map }

    #Rename columns to lower case
    for k, v in column_name_map.items():
        df = df.rename(columns={k: v})

    #finally reset the column name map to use the lower case names
    column_name_map = {v: k for k, v in column_name_map.items()}

    #Now add the derived items to all appropriate maps.
    column_name_map["sm_news_user"] = "sm_news_user"
    codebook_map["sm_news_user"] = { 'description': 'Social Media User', 'values': { 'True': '1', 'False': '0'} }

    # cleanup. remove Non-internet users. 
    df = df[~df["device_type"].isna()]

    # cleanup. Convert values to int.
    df = df.fillna(99)
    df['device_type'] = df['device_type'].astype(int)
    df['census_division'] = df['census_division'].astype(int)
    df['region'] = df['region'].astype(int)
    df['internet_use_freq'] = df['internet_use_freq'].astype(int)
    df['metropolitan'] = df['metropolitan'].astype(int)
    df['survey_lang'] = df['survey_lang'].astype(int)

    # remove party_line (actually party_lean) given that majority are NA.
    df = df.drop(columns=['party_line'])
    del codebook_map['party_line']

    #Convert all categorical variable values to be Object by marking them as strings.
    #Ideally, you want the current 'int' values to be meaningful labels but keeping them as int 
    #and using codebook_map to get descriptions
    categorical =  list(df.columns)
    categorical.remove('qkey')
    categorical.remove('sm_news_user')
    df[categorical] = df[categorical].astype(str)

    categorical =  list(df.columns)
    categorical.remove('qkey')
    target = 'sm_news_user'
    categorical.remove('sm_news_user')

    return df, categorical, target



# # Gradient Boost and XGBoost
def train_model(df, categorical, target):
    # categorical = ['device_type', 'age_category', 'attend_religious_service', 'birth_place', 'census_division',
    #                'region', 'edu_level', 'edu_level2', 'gender', 'hispanic', 'ideology', 'income_range', 'income_tier',
    #                'internet_use_freq','marital_status', 'metropolitan', 'party_and_ideology', 'party_summary', 'party',
    #                'race_combining', 'race_ethnicity', 'voter_registered', 'religion', 'religion_christian_category',
    #                'locale', 'volunteer', 'years_in_us', 'survey_lang']
    # target = 'sm_news_user'

    y_train = df[target]
    train_dict = df[categorical].to_dict(orient='records')
    pipeline = make_pipeline(
        DictVectorizer(sparse=False),
        XGBClassifier(
            learning_rate=0.2,          # eta
            max_depth=3,
            min_child_weight=1,
            n_estimators=115,             # num_boost_round
            objective='binary:logistic',
            eval_metric='auc',
            n_jobs=8,
            random_state=1,
            verbosity=1
        )
    )

    pipeline.fit(train_dict, y_train)
    return pipeline


def save_model(pipeline, output_file):
    with open(output_file, 'wb') as f_out:
        pickle.dump(pipeline, f_out)

#X_train, X_val, dv  = dict_vectorize(df_train, y_train, df_val, y_val)
df, categorical, target = prepare_codebook_and_data_frames()
pipeline = train_model(df, categorical, target)
save_model(pipeline, 'model.bin')
print('Model saved to model.bin')


