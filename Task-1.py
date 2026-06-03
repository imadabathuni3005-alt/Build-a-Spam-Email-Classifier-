import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Load Dataset
data = pd.read_csv("email_spam_dataset.csv")

# Features and Labels
X = data["email_text"]
y = data["label"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(stop_words="english")

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Train Model
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# Model Accuracy
predictions = model.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, predictions)

print(f"\nModel Accuracy: {accuracy * 100:.2f}%")
# Email to Analyze
email_id = 1001

email_text = """
Congratulations!

You have won a FREE laptop and ₹50,000 cash reward.

Click the link below to claim your prize now.

Limited offer!
"""

# Predict Email
email_vector = vectorizer.transform([email_text])

prediction = model.predict(email_vector)[0]
probabilities = model.predict_proba(email_vector)[0]
classes = model.classes_

spam_prob = 0
ham_prob = 0

for i in range(len(classes)):
    if str(classes[i]).lower() == "spam":
        spam_prob = probabilities[i] * 100
    elif str(classes[i]).lower() == "ham":
        ham_prob = probabilities[i] * 100

word_count = len(email_text.split())

print("SMART EMAIL SECURITY SYSTEM")
print(f"\nEmail ID        : {email_id}")
print(f"Words Analyzed  : {word_count}")
print(f"Spam Probability: {spam_prob:.2f}%")
print(f"Ham Probability : {ham_prob:.2f}%")

print(f"\nFinal Result    : {str(prediction).upper()}")

if str(prediction).lower() == "spam":
    print("\nSecurity Alert:")
    print("This email contains promotional and")
    print("high-risk keywords frequently used")
    print("in spam campaigns.")
else:
    print("\nSecurity Status:")
    print("This email appears legitimate and")
    print("does not contain suspicious spam")
    print("patterns.")
