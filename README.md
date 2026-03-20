# 🩺 Health-Care FAQ Chatbot

This project is a simple **AI-based health assistant chatbot** that tries to predict possible diseases based on the symptoms you describe.
The idea is to make the interaction feel natural, like you’re talking to a helpful assistant, while still using machine learning in the background.

It’s built using **Python and Scikit-learn**, and combines basic NLP techniques with a trained model to understand user input and provide useful suggestions.



## 💡 What this chatbot can do

* Understand symptoms written in normal sentences
  *(e.g., “I have stomach pain and fever”)*

* Handle small mistakes or typos
  *(like “feaver” instead of “fever”)*

* Map similar phrases to correct symptoms
  *(“tummy pain” → “stomach_pain”)*

* Predict a possible disease using a trained ML model

* Ask follow-up questions to improve accuracy

* Show:

  * predicted disease
  * confidence level
  * basic description
  * precautions

* Respond in a slightly human way using empathy messages



## 🧠 How it works 

1. You describe your symptoms in a sentence
2. The chatbot extracts important keywords from your input
3. It matches them with known symptoms (even if there are typos)
4. These symptoms are converted into a format the model understands
5. A **Random Forest model** predicts the most likely disease
6. The chatbot asks a few more related questions
7. Finally, it gives you a prediction along with useful information



## 🏗️ Project structure

├── Data/
│   ├── Training.csv
│   ├── Testing.csv
│
├── MasterData/
│   ├── symptom_Description.csv
│   ├── symptom_severity.csv
│   ├── symptom_precaution.csv
│
├── app.py
├── README.md




## ⚙️ Tech Stack

* Python
* Pandas & NumPy
* Scikit-learn
* Random Forest Classifier
* Regex & difflib (for text processing)



## 🚀 Future ideas

* Turn this into a web app 
* Improve NLP using advanced models
* Add voice input
* Use deep learning for better accuracy



## 👩‍💻 About this project

This was built as part of exploring:

* Machine Learning
* NLP basics
* Real-world healthcare applications

The goal was to create something that is not just technical, but also **interactive and useful**.