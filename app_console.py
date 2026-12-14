import pandas as pd
#import streamlit as st
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

#Load The Data
csv_path = Path(__file__).parent.parent / "lib"/"spam.csv"
df = pd.read_csv(csv_path)

df.columns = ['label', 'message']

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['message'])

model = MultinomialNB()
model.fit(X, df['label'])

#Interface
print("Scam SMS Detector")
while True:
    sms = input("\nPaste your SMS: ")

    if sms.lower() == "exit":
        break
    result = model.predict(vectorizer.transform([sms]))[0]
    if result == "spam":
        print("Scam, do not click any link!!!")
    else:
        print("Safe, looks like a normal text.")