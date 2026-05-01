# Email Spam Classifier using Logistic Regression

# Step 1: Import Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Step 2: Load Dataset from CSV
df = pd.read_csv("spam.csv", encoding="latin-1")

# Keep only the relevant columns
df = df[["v1", "v2"]]
df.columns = ["label", "message"]

# Convert labels to numeric: ham = 0, spam = 1
df["label"] = df["label"].map({"ham": 0, "spam": 1})

# Step 3: Split Dataset
X = df["message"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Step 4: Convert Text into Numbers
vectorizer = CountVectorizer()

X_train_counts = vectorizer.fit_transform(X_train)
X_test_counts = vectorizer.transform(X_test)

# Step 5: Create and Train Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_counts, y_train)

# Step 6: Predict
y_pred = model.predict(X_test_counts)

# Step 7: Evaluate Model
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Step 8: Test New Email
new_email = [input("Enter an email message to classify: ")]

new_email_count = vectorizer.transform(new_email)
prediction = model.predict(new_email_count)

if prediction[0] == 1:
    print("\nPrediction: Spam Email")
else:
    print("\nPrediction: Not Spam Email")