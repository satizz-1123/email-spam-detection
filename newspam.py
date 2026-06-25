import pandas as pd
import re
import pickle
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# =====================================
# LOAD DATASETS
# =====================================

print("Loading datasets...")

df1 = pd.read_csv("completeSpamAssassin.csv")
df2 = pd.read_csv("enronSpamSubset.csv")
df3 = pd.read_csv("lingSpam.csv")

# Keep only required columns

df1 = df1[['Body', 'Label']]
df2 = df2[['Body', 'Label']]
df3 = df3[['Body', 'Label']]

# Merge datasets

df = pd.concat([df1, df2, df3], ignore_index=True)

print("Before removing duplicates:", len(df))

df.drop_duplicates(inplace=True)

print("After removing duplicates :", len(df))

# =====================================
# CLEAN DATA
# =====================================

df.dropna(inplace=True)

df['Body'] = df['Body'].astype(str)

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

df['Body'] = df['Body'].apply(clean_text)

# Remove empty emails

df = df[df['Body'] != ""]

print("\nFinal Dataset Size:", len(df))

print("\nLabel Distribution:")
print(df['Label'].value_counts())

# =====================================
# TF-IDF FEATURE EXTRACTION
# =====================================

print("\nConverting text to numerical features...")

vectorizer = TfidfVectorizer(
    stop_words='english',
    max_features=5000
)

X = vectorizer.fit_transform(df['Body'])

y = df['Label']

# =====================================
# TRAIN TEST SPLIT
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =====================================
# TRAIN MODEL
# =====================================

print("\nTraining model...")

model = MultinomialNB()

model.fit(X_train, y_train)

# =====================================
# PREDICTIONS
# =====================================

predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions
)

# =====================================
# RESULTS
# =====================================

print("\n" + "=" * 60)
print("EMAIL SPAM DETECTION SYSTEM")
print("=" * 60)

print("Dataset Size :", len(df))
print("Training Data:", X_train.shape[0])
print("Testing Data :", X_test.shape[0])

print(f"Accuracy     : {accuracy * 100:.2f}%")

print("=" * 60)

print("\nClassification Report\n")

print(
    classification_report(
        y_test,
        predictions
    )
)

# =====================================
# CONFUSION MATRIX
# =====================================

cm = confusion_matrix(
    y_test,
    predictions
)

plt.figure(figsize=(6,5))
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.colorbar()
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# =====================================
# SAVE MODEL
# =====================================

pickle.dump(
    model,
    open("model.pkl", "wb")
)

pickle.dump(
    vectorizer,
    open("vectorizer.pkl", "wb")
)

print("\nModel Saved Successfully!")
print("Files created:")
print("1. model.pkl")
print("2. vectorizer.pkl")

# =====================================
# USER TESTING
# =====================================

while True:

    print("\nType 'exit' to quit")

    email = input("\nEnter Email Text: ")

    if email.lower() == "exit":
        print("Program Closed")
        break

    email = clean_text(email)

    vector = vectorizer.transform([email])

    result = model.predict(vector)

    if result[0] == 1:
        print("\nPrediction : SPAM EMAIL")
    else:
        print("\nPrediction : NOT SPAM EMAIL")