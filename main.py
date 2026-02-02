import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib
import nltk
import re

nltk.download("punkt")

df = pd.read_csv("emotion_dataset.csv")

df["emotion"] = df["emotion"].replace({
    "happiness": "joy",
    "love": "joy",
    "surprise": "joy",
    "hate": "anger",
    "disgust": "anger",
    "boredom": "sadness"
})

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)           
    text = re.sub(r'[^a-zA-Z\s]', '', text)       
    text = re.sub(r"\s+", " ", text).strip()     
    return text

df["text"] = df["text"].apply(clean_text)

X_train, X_test, y_train, y_test = train_test_split(df["text"], df["emotion"], test_size=0.2, random_state=42)

model = Pipeline([
    ("vectorizer", CountVectorizer(ngram_range=(1,2), stop_words="english")),
    ("classifier", LogisticRegression(max_iter=1000))
])

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(" Classification Report:\n", classification_report(y_test, y_pred))

vectorizer = model.named_steps["vectorizer"]
classifier = model.named_steps["classifier"]

for i, emotion in enumerate(classifier.classes_):
    top10 = classifier.coef_[i].argsort()[-10:]
    top_words = [vectorizer.get_feature_names_out()[j] for j in top10]
    print(f" Top words for {emotion}: {top_words}")

joblib.dump(model, "emotion_model.pkl")
print(" Model saved as emotion_model.pkl")

while True:
    user_input = input("\n Enter a sentence (or type 'exit' to quit): ")
    if user_input.lower() == "exit":
        break
    user_input = clean_text(user_input)
    prediction = model.predict([user_input])[0]
    print(" Detected Emotion:", prediction)
