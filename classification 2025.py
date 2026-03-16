import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack, csr_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------
# 1. Load dataset
# -------------------------------


# Load CSV
df = pd.read_csv(r"C:\Users\pc\Downloads\Customer_Sentiment.csv")
print(df.head())

# -------------------------------
# 2. Encode target column 'gender'
# -------------------------------
le_gender = LabelEncoder()
df["gender"] = le_gender.fit_transform(df["gender"])  # encode once

# -------------------------------
# 3. Encode other categorical columns
# -------------------------------
categorical_cols = [
    "age_group", "region", "product_category",
    "purchase_channel", "platform", 
    "issue_resolved", "complaint_registered",
    "sentiment"
]

for col in categorical_cols:
    df[col] = LabelEncoder().fit_transform(df[col])

# -------------------------------
# 4. Convert text column to TF-IDF features
# -------------------------------
tfidf = TfidfVectorizer()
X_text = tfidf.fit_transform(df["review_text"])

# -------------------------------
# 5. Combine numerical/categorical + text features
# -------------------------------
X_numeric = df.drop(["gender", "review_text"], axis=1).astype(float)
X_combined = hstack([csr_matrix(X_numeric.values), X_text])

y = df["gender"]

# -------------------------------
# 6. Split data into train/test
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_combined, y, test_size=0.2, random_state=42
)

# -------------------------------
# 7. Train RandomForest model
# -------------------------------
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# -------------------------------
# 8. Confusion Matrix Visualization
# -------------------------------
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Gender Classification - Confusion Matrix")
plt.show()

# -------------------------------
# 9. Model Evaluation
# -------------------------------
acc = accuracy_score(y_test, y_pred)
print("Accuracy:", acc)
print("Classification Report:\n", classification_report(y_test, y_pred))

# -------------------------------
# 10. Predict a new value (example: first row)
# -------------------------------
new_pred = model.predict(X_combined[0])
pred_gender = le_gender.inverse_transform([new_pred[0]])  # use the SAME encoder
print("Prediction for new value (gender):", pred_gender[0])

# -------------------------------
# 11. Check missing values
# -------------------------------
df.replace("", pd.NA, inplace=True)
print("Checking for missing values in each column of the dataset:")
print(df.isnull().sum())







