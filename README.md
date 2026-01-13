# Capstone Project for ML Zoomcamp 2025 
(https://github.com/DataTalksClub/machine-learning-zoomcamp/tree/master/projects)



### Terminology 

Some terminology and acronyms that are used both in documentation and code.

- Social Media - SM/sm
- Facebook - FB/fb
- Instagram - IG/ig
- TikTok - TT/tt
- X - X/x
- User | Responder | Survey Responder - are used to refer to one user's responses that translates to one row of data.
- Raw Dataset | Original Dataset - Refers to the as-is downloaded copy of the data from the data source.
- EDA|eda - Exploratory Data Analysis



# Description

Using survey data conducted by PEW research on social media of US residents, determine if profile of a person can predict if the person will be a  candidate consumer of news on social media. The data is a result of a survey on four Social Media (SM) platforms - Facebook (FB), X (X), Instagram(IG), TikTok (TT). 

The original dataset contains data about:

- **Tier 1**: User (urvey responde) profile information with no social media information
- **Tier 2**: General social media use information of the responder
- **Tier 3**: Four SM Specific sets of data, one for each of the four SM platforms that users were questioned on.

This data contains ~195 columns. However, only a subset of the data was used for training. The details are described in the next section.

Goal of the project is to predict target column "sm_news_user" using a subset of data that does not have specific social media survey results. 
This used just the *Tier 1* data. 


## Aim of Project

Goal of the project is to predict target column "sm_news_user" using a subset of data that does not have specific social media survey results. 
This used just the Tier1 and Tier2 data. 

Target: ***sm_news_user*** is a boolean column that indicates if a user is using a Social Media platform for news consumption. This variable was derived by merging (does user use SM for news media from any [1+] of the platforms). 

For this project, the data was explored, modeled and analysed twice. 

### First (Discarded) Analysis

The Jupyter Notebook and Analysis is in a subfolder: **eda_with_sm_data/notebook_sm.ipynb** 

First attempt to understand the data, and see if we can get consistently higher predictability if the survey responder (user) will be a candidate for Social Media NEWS consumption. In this EDA, we retain a couple of Social Media general fields and also add a few derived fields. However, we have removed all data/columns pertaining to specif Social Media like FB, X, TikTok and Instagram. The majority of data retained is pertaining to the survey responder (user) preferences and attributes plus a few generic Social Media specific items

The goal was to see if there are tendencies and qualities in the responder data that would indicate if a responder is a potential subscriber of social media news without getting lots of survey responses they provided. The idea is to see if the responder's profile has implicit bias/tendencies to predict with reliability.

*The Social Media Specific variables used are:*

use_all - True if user uses all 4 Social Media Platforms
sm_users - Is a social Media user [DERIVED VARIABLE]
sm_usage" - Frequency of usage of social media categorized into values 1-6 ranging high to low usage [DERIVED VARIABLE]
sm_news_user - Uses Social Media for News Consumption [ TARGET ]

The model results for this analysis consistently showed 0.83-0.85 AUC.
- Logistic Regresion - 0.840
- Cross Validation - 0.839
- Decision Tree Classifier - 0.828
- Random Forest - 0.842
- XGBoost - 0.845

#### Why it was discarded
While the results were promising the bias towards the SM specific variables use_all, sm_users, sm_usage was very high. While this is very intuitive and makes sense - 'A heavy social media user is also consumer of news on social media', this does not tell anything about the population itself.
So the 2nd analysis was done without the SM user specific data

### Second (Final) Analyis

The Jupyter Notebook and Analysis is under the folder: **notebook.ipynb**

The main difference is that this was done with just the user profile data (Tier 1) to see if we can predict the usage of social media for news using just the general data. The results were more modest but did show accuracy of up to **0.73 AUC**

- Logistic Regresion - 0.723
- Cross Validation - 0.726
- Decision Tree Classifier - 0.710
- Random Forest - 0.724
- XGBoost - 0.729

While the results were not as impressive, it did show other factors playing more important roles - such as age_category, survey language, internet usage etc.

## Research/Survey Dataset

### Data Source: https://www.pewresearch.org/dataset/american-trends-panel-wave-144/

Location of raw downloaded contents from this link: raw/

**ATP W144 Codebook.xlsx** 
This file contains the data definition or schema of the data with labels and descriptions. This is used by converting to codebook.csv during EDA and training.

**ATP W144 Methodology.pdf**
A description of how PEW collected the data.

**ATP W144 Questionnaire.pdf**
This is a description of the survey questionnarire that each participant/respondent answered. This translates to 1 row of *ATP W144.csv*, the raw data.

**ATP W144 Readme.txt**
This documentation file provides details on the Pew Research Center's American Trends Panel Wave 144 survey, conducted March 18-24, 2024, with 10,287 internet users and additional non-internet users, focusing on social media platforms (Facebook, Instagram, X/Twitter, TikTok). It includes survey methodology, variable explanations, analysis weights, and links to related publications on news consumption and political navigation on these platforms.

**ATP W144.csv**
This CSV dataset contains survey responses from 10,454 U.S. adults, including variables on social media usage patterns, reasons for use, content sources, and experiences across Facebook, Instagram, X (Twitter), and TikTok. It also includes demographic information, interview metadata, and survey weights for population-level analysis.

## Data and MetaData Files Used in this Project

- **codebook.csv**: is a csv copy of raw/ATP W144 Codebook.xslx
- **data.csv**:  is a copy of raw/ATP W144.csv. This was created to keep the raw data clean.

# Instructions

### Option 1: Download FastAPI SM News Prediction From DockerHub and Test
https://hub.docker.com/repository/docker/dvsrinath/mlzoomcamp_capstone/general

Prerequisite: 
Needs docker runtime available from a shell. That is, you can run docker and docker--version successfully from a Terminal
Assumes connection to dockerhub and are able to download images.

- On a Terminal, download and run docker image:

```
docker pull dvsrinath/mlzoomcamp_capstone:1.0.0
docker run -p 9696:9696 dvsrinath/mlzoomcamp_capstone:1.0.0

```
The output of a successfully running docker image/app looks something like this:

```
~ % docker run -p 9696:9696 dvsrinath/mlzoomcamp_capstone:1.0.0
INFO:     Started server process [1]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:9696 (Press CTRL+C to quit)
INFO:     192.168.65.1:33584 - "GET /docs HTTP/1.1" 200 OK
```

- Open this in a browser: http://localhost:9696/docs
- Expand the green POST section by clicking on it
- Click on "Try it Out"
- Copy contents of EITHER ***pos_example.json*** or ***neg_example.json*** and paste it in the Request Body's Edit Value section.
  (Overwrite the default contents)
  pos_example.json - https://github.com/sdronava/mlzoomcamp_capstone2/blob/main/pos_example.json
  neg_example.json - https://github.com/sdronava/mlzoomcamp_capstone2/blob/main/neg_example.json
- Click on Execute
- Scroll down and check Responses section. A successful response looks like this (the response is true/false depending on pos or neg example):

```
Request URL
http://localhost:9696/predict
Server response
Code	Details
200	
Response body
Download
{
  "social_median_for_news_user_probability": 0.5373066663742065,
  "social_median_for_news_user": true
}
Response headers
 content-length: 97 
 content-type: application/json 
 date: Tue,13 Jan 2026 16:50:07 GMT 
 server: uvicorn 

```
- Try your own json inputs!



### Option 2: Building Docker Image Locally 

The instructions to build a local docker image instead of running it from the image in DockerHub are described below. This project used Astral's  "uv" (https://astral.sh/blog/uv) as package and dependency manager. If you use something else, please follow equivalent instructions.

- GitHub Source Code URL: https://github.com/sdronava/mlzoomcamp_capstone2 
- On a Terminal, Run the following commands that:
   - download source code
   - cd to downloaded folder
   - sync dependencies with downloaded uv.lock file
   - build docker image
   - run docker image

```
git clone https://github.com/sdronava/mlzoomcamp_capstone2.git
cd mlzoomcamp_capstone2
uv sync
docker build -t test_srinath_capstone:latest .
docker run -p 9696:9696 test_srinath_capstone:latest

```

Once this is done, the istructions to test the application are exactly the same as in Option 1. Please refer to that documentation

### Option 3: Testing Final Model on local

To test the model locally directly using Python, you need to do the following:

- GitHub Source Code URL: https://github.com/sdronava/mlzoomcamp_capstone2 
- On a terminal, do the following:
    - Download the source code for the project using URL given above.
    - cd to the folder
    - sync dependencies with downloaded uv.lock file
    - Add additional dependencies used for training by doing a pip install
    - Run train.py to build the model.
    - Run predict.py to run the model locally on port 9696
    - On a different terminal, run test.py


```
git clone https://github.com/sdronava/mlzoomcamp_capstone2.git
cd mlzoomcamp_capstone2
uv sync
uv pip install -r requirements_train.txt
uv run python train.py
uv run python test.py
negative result: 0.073395506
positive result: 0.53730667

```

### Option 4: Validating EDA from Jupyter notebook.ipynb Locally

Load the Jupyter Notebook called notebook.ipynb OR browse the file on GitHub to see the results.

The dependencies needed to run notebook.ipynb are provided in the files:
- requirements_notebook.txt
- pyproject_notebook.toml

Use the appropriate file for your environment and test it out.

# GIT Repo and Screenshot Captures

## Contents of GIT repository

| Name | Description |
|------|-------------|
| codebook.csv | data or schema definition with labels and descriptions of fields and values |
| data.csv | a copy of the survey data used for analysis|
| Dockerfile | Dockerfile with the |
| model.bin | The final xgboost based model that is served via Docker |
| notebook.ipynb | EDA and Model testing that was used create the final model.bin |
| predict.py | FastAPI app runing on uvicorn webserver, served via Docker |
| pyproject.toml | uv project toml file used to build the docker image|
| rough | A folder with some data that was collected and saved manually or using code snippets, left for personal reference |
| test.py | A way to test the model created using train.py. The instructions to run are given in the insturctions section |
| train.py | The final selected model was built and saved using train.py. The output model.bin is used by Dockerfile |
| | |
| eda_with_sm_data | The Jupyter notebook for the discarded analysis with Social Media data|
| raw | The original data source and all the files that were downloaded from PEW research site |
| README.md | This file |
| pyproject_notebook.toml | The toml file that has dependencies to run the notebook.ipynb
| requirements_notebook.txt | The requirements.txt file to be used to load and test notebook.ipynb |
| requirements_train.txt | The requirements.txt used to run train.py and test test.py

| uv.lock | uv.lock |


```
 uv pip install -r requirements.txt
 uv run python train.py
 uv run python test.py

docker build -t srinath/mlzoomcamp_capstone:1.0.0 .

 docker image ls
 srinath/mlzoomcamp_capstone:1.0.0                                                      f586e3b119e9        272MB           65MB

 ```


## Local Fast App Execution Proof

Attached images from a local run of flyway.io:

### Positive Use Cases

![localhost positive usecase 1](screenshots/localhost_app_1_pos.png)
![localhost positive usecase 2](screenshots/localhost_app_2_pos.png)

### Negative Use Case
![localhost negative usecase](screenshots/localhost_app_1_neg.png)


### pyproject.toml 
Dependencies to run the FastAPI app on Docker. 

```
[project]
name = "mlzoomcamp-capstone2"
version = "0.1.0"
description = "Add your description here"
readme = "README.md"
requires-python = ">=3.13"
dependencies = [
    "fastapi>=0.128.0",
    "openpyxl>=3.1.5",
    "pydantic>=2.12.5",
    "scikit-learn>=1.8.0",
    "uvicorn>=0.40.0",
    "xgboost>=3.1.3",
]
```

