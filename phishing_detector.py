
import re
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, classification_report

# Sample email dataset
data = {
    "email": [
        "Win a free prize now click this link",
        "Your bank account is blocked verify your password",
        "Claim your lottery reward immediately",
        "Update payment details urgently",
        "You won a cash prize click here",
        "Confirm your account to avoid suspension",
        "Send your OTP to receive your reward",
        "Urgent action required verify your account",
        "Free gift waiting claim now",
        "Click here to claim your lottery money",
        "Your account will be closed verify now",
        "Congratulations you have won a free gift",
        "Meeting scheduled for tomorrow morning",
        "Please find the attached project report",
        "Your college assignment is due Friday",
        "Thank you for attending the meeting",
        "The exam timetable has been published",
        "Please review the presentation slides",
        "Your appointment is confirmed",
        "The team meeting starts at ten",
        "Here are the lecture notes",
        "Please submit your project before deadline",
        "Your order has been delivered",
        "The class schedule is available",
        "Verify your bank details immediately",
        "Click this link to get free money",
        "Your password expires today update it now",
        "Please attend the project review tomorrow",
        "The assignment document is attached",
        "Your interview is scheduled for Monday",
        "Congratulations claim your reward now",
        "Send your account password to confirm",
        "The workshop starts at nine AM",
        "Please check the meeting agenda",
        "Your payment receipt is attached",
        "Urgent click here to unlock your account",
        "Download the free prize now",
        "The examination will begin next week",
        "Please share the project presentation",
        "Your registration is successfully completed"
    ],
    "label": [
        "Phishing", "Phishing", "Phishing", "Phishing",
        "Phishing", "Phishing", "Phishing", "Phishing",
        "Phishing", "Phishing", "Phishing", "Phishing",
        "Safe", "Safe", "Safe", "Safe",
        "Safe", "Safe", "Safe", "Safe",
        "Safe", "Safe", "Safe", "Safe",
        "Phishing", "Phishing", "Phishing", "Safe",
        "Safe", "Safe", "Phishing", "Phishing",
        "Safe", "Safe", "Safe", "Phishing",
        "Phishing", "Safe", "Safe", "Safe"
    ]
}

df = pd.DataFrame(data)

# Feature extraction
def extract_features(email):
    email = email.lower()

    url_count = len(re.findall(r'https?://|www\.', email))
    suspicious_words = [
        "verify", "urgent", "password", "otp",
        "prize", "free", "click", "bank",
        "claim", "account", "money"
    ]

    keyword_count = sum(email.count(word) for word in suspicious_words)
    exclamation_count = email.count("!")
    return [url_count, keyword_count, exclamation_count]

# Text feature extraction
vectorizer = TfidfVectorizer()
X_text = vectorizer.fit_transform(df["email"])

# Additional email features
X_extra = csr_matrix([
    extract_features(email) for email in df["email"]
])

X = hstack([X_text, X_extra])
y = df["label"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25,
    random_state=42, stratify=y
)

# Train ML model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Model evaluation
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nPHISHING EMAIL DETECTION MODEL")
print("=" * 40)
print("Model Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

# Confusion matrix
cm = confusion_matrix(
    y_test, predictions,
    labels=["Phishing", "Safe"]
)

print("Confusion Matrix:")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Phishing", "Safe"]
)

display.plot(cmap="Blues")
plt.title("Phishing Email Detection")
plt.show()

# Predict new emails
while True:
    email = input("\nEnter email text (or exit): ")

    if email.lower() == "exit":
        print("Program closed.")
        break

    text_features = vectorizer.transform([email])
    extra_features = csr_matrix([extract_features(email)])

    final_features = hstack([
        text_features, extra_features
    ])

    result = model.predict(final_features)[0]

    print("Email Classification:", result)
