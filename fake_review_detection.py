# Fake Online Review Detection
# Install dependencies: pip install pandas numpy scikit-learn textblob matplotlib seaborn joblib scipy

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from textblob import TextBlob
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from scipy.sparse import hstack
import joblib

# ─── 1. Load & Preprocess Datasets ───────────────────────────────────────────

kaggle_df = pd.read_csv(r"C:\Users\user\Downloads\Fake Online Review Detection\deceptive-opinion.csv")
mendeley_df = pd.read_csv(r"C:\Users\user\Downloads\reviews_dataset.csv")

# Label encoding for Kaggle dataset
kaggle_df["label"] = kaggle_df["deceptive"].map({
    "truthful": 0,
    "deceptive": 1
})
kaggle_df = kaggle_df[["text", "label"]]

# Label encoding for Mendeley dataset
mendeley_df["label"] = mendeley_df["label"].map({
    "genuine": 0,
    "fake": 1
})
mendeley_df = mendeley_df[
    ['text', 'PM Ratio', 'FPSP Ratio', 'Review Length',
     'RW Ratio', 'Sentiment', 'Generalization', 'Passive Voice',
     'Total reviewer reviews', 'Account type',
     'Useful votes ', 'Attached Medias', 'label']
]

# Combine datasets
combined_df = pd.concat([kaggle_df, mendeley_df], ignore_index=True)
combined_df.fillna(0, inplace=True)
combined_df.to_csv("combined_reviews.csv", index=False)
print("✅ Preprocessing complete.")

df = pd.read_csv("combined_reviews.csv")

# ─── 2. Exploratory Data Analysis (EDA) ──────────────────────────────────────

## Class Distribution
sns.countplot(x="label", data=df)
plt.xlabel("Label (0 = Genuine, 1 = Fake)")
plt.title("Class Distribution")
plt.show()

## Review Length vs Review Type
df["review_length"] = df["text"].apply(lambda x: len(str(x).split()))
sns.boxplot(x="label", y="review_length", data=df)
plt.title("Review Length vs Review Type")
plt.show()

## Text Sentiment Distribution
df["text_sentiment"] = df["text"].apply(
    lambda x: TextBlob(str(x)).sentiment.polarity
)
sns.histplot(df["text_sentiment"], bins=30, kde=True)
plt.title("Text Sentiment Distribution")
plt.show()

## Sentiment Mismatch vs Review Type
df["sentiment_mismatch"] = abs(df["text_sentiment"] - df.get("Sentiment", 0))
sns.boxplot(x="label", y="sentiment_mismatch", data=df)
plt.title("Sentiment Mismatch vs Review Type")
plt.show()

## Correlation Heatmap
numeric_df = df.select_dtypes(include=["int64", "float64"])
plt.figure(figsize=(10, 6))
sns.heatmap(numeric_df.corr(), cmap="coolwarm", annot=False)
plt.title("Correlation Heatmap")
plt.show()

# ─── 3. Feature Engineering ───────────────────────────────────────────────────

tfidf = TfidfVectorizer(
    max_features=5000,
    stop_words="english",
    ngram_range=(1, 2)
)
X_text = tfidf.fit_transform(df["text"])

numeric_features = df.drop(columns=["text", "label"])
X_numeric = numeric_features.values
numeric_feature_names = numeric_features.columns.tolist()

joblib.dump(numeric_feature_names, "numeric_features.pkl")

X = hstack([X_text, X_numeric])
y = df["label"]

joblib.dump(X, "X_features.pkl")
joblib.dump(y, "y_labels.pkl")
joblib.dump(tfidf, "tfidf_vectorizer.pkl")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ─── 4. Model Training ────────────────────────────────────────────────────────

model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42
)
model.fit(X_train, y_train)

joblib.dump(model, "fake_review_model.pkl")
joblib.dump(X_test, "X_test.pkl")
joblib.dump(y_test, "y_test.pkl")
print("✅ Model training complete.")

# ─── 5. Model Evaluation ─────────────────────────────────────────────────────

y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# ─── 6. Real-Time Prediction ──────────────────────────────────────────────────

model = joblib.load("fake_review_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")
numeric_features = joblib.load("numeric_features.pkl")

def predict_fake_probability(review_text):
    sentiment = TextBlob(review_text).sentiment.polarity
    sentiment_mismatch = abs(sentiment)
    text_vector = tfidf.transform([review_text])
    numeric_vector = np.zeros((1, len(numeric_features)))
    if "sentiment_mismatch" in numeric_features:
        idx = numeric_features.index("sentiment_mismatch")
        numeric_vector[0, idx] = sentiment_mismatch
    combined = hstack([text_vector, numeric_vector])
    return model.predict_proba(combined)[0][1]

# Test reviews (uncomment to try different examples)
# review = "This hotel is absolutely amazing. Best experience ever!"
# review = "Excellent hotel. Perfect service. Will recommend to everyone."
# review = "The room was clean and spacious, but the WiFi was slow. Breakfast was decent."
review = "I loved loved loved this hotel!!! Amazing amazing amazing stay!!!"
# review = "I stayed here for 3 nights during a business trip. Check-in was quick, and staff helped with early checkout."
# review = "This is the best hotel in the city. Five stars. You must stay here!"
# review = "Stayed here for two nights. The room was clean, AC worked fine, but parking was limited. Overall a decent stay."
# review = "Hotel was okay for the price. Staff was polite. Nothing extraordinary but no major complaints."
# review = "Check-in took longer than expected and the elevator was slow, but the location was convenient for my meetings."
# review = "I stayed here during a conference last week. Breakfast was crowded in the mornings but staff managed it well."
# review = "Best hotel ever! Five stars! Highly recommended to everyone!"
# review = "Amazing amazing amazing experience!!! Loved everything!!!"

score = predict_fake_probability(review)
print(f"✅ Fake Probability Score: {score:.2f}")
