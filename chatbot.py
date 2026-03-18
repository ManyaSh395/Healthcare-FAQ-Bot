import re  #regular expression library - split text into words
import random  #random library - choose a random response, like an empathy quote to make the bot feel human
import pandas as pd
import numpy as np
import csv # csv library - read csv files, which is how we will store our data
from sklearn import preprocessing
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from difflib import get_close, get_close_matches # used to handle typos in user input, by finding the closest match to a word in our dataset   
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning) # ignore warnings from sklearn, which can be overwhelming for a beginner


# ----------load data-------------
training = pd.read_csv('Data/Training.csv')
testing = pd.read_csv('Data/Testing.csv')

# clean duplicate column names - csv files can sometimes have duplicate column names, which causes issues when loading into pandas
training.columns = training.columns.str.replace(r"\.d+$", "", regex=True)
testing.columns = testing.columns.str.replace(r"\.d+$", "", regex=True)
training = training.loc[:, ~training.columns.duplicated()]
testing = testing.loc[:, ~testing.columns.duplicated()]  

#feature and labels
cols = training.columns[:-1]
x = training[cols]
y = training['prognosis']

# level encoding - convert the text labels into numbers, which is what the machine learning model can understand
le = preprocessing.LabelEncoder()
y = le.fit_transform(y)

# train test split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.33, random_state=42)

#model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(x_train, y_train)

# ----------disctionaries-------------
severityDict = {}
descList = {}
precautionDict = {}
symptoms_dict = {symptoms: idx for idx, symptoms in enumerate(x)}

def getDescription():
    with open('MasterData/symptom_Description.csv') as csv_file:
        for row in csv.reader(csv_file):
            descList[row[0]] = row[1]
            
def getSeverity():
    with open('MasterData/symptom_severity.csv') as csv_file:
        for row in csv.reader(csv_file):
            try:
                severityDict[row[0]] = int(row[1])
            except:
                pass

def getPrecautions():
    with open('MasterData/symptom_precautions.csv') as csv_file:
        for row in csv.reader(csv_file):
            precautionDict[row[0]] = [row[1], row[2], row[3], row[4]]
            
#--------------symptom extractor------------------
#predefined synonym mapping
symptom_synonyms = {
    "stomach ache": "stomach_pain",
    "belly pain": "stomach_pain",
    "tummy pain": "stomach_pain",
    "loose motion": "diarrhea",
    "motions": "diarrhea",
    "high temperature": "fever",
    "temperature": "fever",
    "feaver": "fever",
    "coughing": "cough",
    "throat pain": "sore_throat",
    "cold": "chills",
    "breathing issue": "breathlessness",
    "shortness of breath": "breathlessness",
    "body ache": "muscle_pain",
}

def extract_symptoms(user_input, all_symptoms):
    extracted=[]
    text = user_input.lower().replace("-", " ")
    
    #symptom replacement
    for phrase, mapped in symptom_synonyms.items():
        if phrase in text:
            extracted.append(mapped)

    # extract match
    for symptom in all_symptoms:
        if symptom.replace("-", " ") in text:
            extracted.append(symptom)
            
    # typo handling(Fuzzy matching)
    words = re.findall(r"\w+", text)
    for word in words:
        close = get_close_matches(word, [s.replace("_", " ") for s in all_symptoms], n=1, cutoff=0.8)
        if close:
            for sym in all_symptoms:
                if sym.replace("_", " ") == close[0]:
                    extracted.append(sym)

    return list(set(extracted))


#----------------prediction--------------------
