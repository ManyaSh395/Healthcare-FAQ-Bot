import re  #regular expression library - split text into words
import random  #random library - choose a random response, like an empathy quote to make the bot feel human
import pandas as pd
import numpy as np
import csv # csv library - read csv files, which is how we will store our data
from sklearn import preprocessing
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from difflib import get_close_matches # used to handle typos in user input, by finding the closest match to a word in our dataset   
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
    with open('MasterData/symptom_precaution.csv') as csv_file:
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
def predict_disease(symptoms_list):
    input_vector = np.zeros(len(symptoms_dict))
    for symptom in symptoms_list:
        input_vector[symptoms_dict[symptom]] = 1
        
    pred_prob = model.predict_proba([input_vector])[0]
    pred_class = np.argmax(pred_prob)
    disease = le.inverse_transform([pred_class])[0]
    confidence = round(pred_prob[pred_class] * 100, 2)
    return disease, confidence, pred_prob


#--------------------empathy quotes----------------------
quotes = [
    "I'm sorry to hear that you're not feeling well. I'm here to help you.",
    "I understand that you're going through a tough time. Let's see how I can assist you.",
    "Your health is important to me. Let's work together to find a solution.",
    "I know it can be frustrating to deal with symptoms. I'm here to support you.",
    "You're doing the right thing by seeking help. Let's figure this out together."
]


#---------------------main chatbot function----------------------
def chatbot():
    getSeverity()
    getDescription()
    getPrecautions()
    
    print("Hello! I'm your health assistant chatbot.")
    print("Hello! Please answer a few questions so I can understand your condition better.")

    # Basic info
    name = input("👉 What is your name? : ")
    age = input("👉 Please enter your age: ")
    gender = input("👉 What is your gender? (M/F/Other): ")

    #Initial symptoms
    symptoms_input = input("Describe your symptoms in a sentence (eg. I have fever and stomach pain): ")
    symptoms_list = extract_symptoms(symptoms_input, cols)

    if not symptoms_list:
        print("Sorry i couldn't detect valid symptoms. Please try again with more details")
        return

    print(f"✅ Detected symptoms: {', '.join(symptoms_list)}")

    num_days = int(input("👉 For how many days have you had these symptoms? : "))
    severity_scale = int(input("👉 On a scale of 1-10, how severe do you feel your condition is? : "))
    pre_exist = input("👉 Do you have any pre-existing conditions (e.g., diabetes, hypertension)? : ")
    lifestyle = input("👉 Do you smoke, drink alcohol, or have irregular sleep? : ")
    family = input("👉 Any family history of similar illness? : ")

    #-------------------------Initial prediction----------------------
    disease, confidence, proba = predict_disease(symptoms_list)

    #--------------------------guided questions----------------------
    print("\n🤔 Let me ask you some more questions related to", disease)
    disease_symptoms = list(training[training['prognosis'] == disease].iloc[0][:-1].index[
        training[training['prognosis'] == disease].iloc[0][:-1] == 1
    ])
    
    asked = 0
    for sym in disease_symptoms:
        if sym not in symptoms_list:
            ans = input(f" Do you also have {sym.replace('_', ' ')}? (yes/no) : ").strip().lower()
            if ans == "yes":
                symptoms_list.append(sym)
            asked += 1
            

    #-------------------------final prediction----------------------
    disease, confidence, proba = predict_disease(symptoms_list)

    print("\n---------------- Result ----------------")
    print(f"🩺 Based on your answers, you may have **{disease}**")
    print(f"🔎 Confidence: {confidence}%")
    print(f"📖 About: {descList.get(disease, 'No description available.')}")

    if disease in precautionDict:
        print("\n🛡️ Suggested precautions:")
        for i, prec in enumerate(precautionDict[disease], 1):
            print(f"{i}. {prec}")

    # Random empathy quote
    print("\n💡 " + random.choice(quotes))
    print("\nThank you for using the chatbot. Wishing you good health,", name + "!")

#-------------------run chatbot----------------------
if __name__ == "__main__":
    chatbot()
    
    