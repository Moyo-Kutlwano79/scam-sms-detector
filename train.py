import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
from pathlib import Path

#Load Dataset
csv_path = Path(__file__).parent.parent / "lib"/"spam.csv"
print("looking for file at: ", csv_path)

df = pd.read_csv(csv_path)
print(df.head())
print("Total messages: ", len(df))

#df = pd.read_csv('lib/spam.csv', encoding = 'latin-1')[['v1','v2']]
df.columns = ['label', 'message']

#Split Data
X_train, X_test, y_train, y_test = train_test_split(df['message'],df['label'], test_size = 0.2, random_state = 42)

#Convert Words Into Numbers
vectorizer = TfidfVectorizer()
X_train_vector = vectorizer.fit_transform(X_train)
X_test_vector = vectorizer.transform(X_test)

#Training Our Model
model = MultinomialNB()
model.fit(X_train_vector, y_train)

#Testing Our Model
predict = model.predict(X_test_vector)

#Display Accuracy Of The Model
print("Accuracy: ", accuracy_score(y_test, predict))

#Test For Common Scam
test_sms = ["Your Capitec account is blocked click here to verify"]
print(model.predict(vectorizer.transform(test_sms)))
