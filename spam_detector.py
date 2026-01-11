import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("spam.csv", encoding="latin-1")
# Delete unnecessary columns
df = df.drop(columns=["Unnamed: 2", "Unnamed: 3", "Unnamed: 4"])

# Rename columns
df.columns = ["label", "message"]
# Convert labels to numbers
df["label"] = df["label"].map({"spam": 1, "ham": 0})
print(df.head())
print("\nShape:", df.shape)
print("\nLabel value counts:")#counts how many times each label appear
print(df["label"].value_counts())

# Split data into input (X) and output (y)
X = df["message"]
y = df["label"]
# Train-test split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

# Convert text to numbers
vectorizer = CountVectorizer()

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print("Vectorization complete")

# Train the model
model = MultinomialNB()
model.fit(X_train_vec, y_train)

print("Model trained on real dataset")

# Predict on test data
y_pred = model.predict(X_test_vec)

# Check accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)





