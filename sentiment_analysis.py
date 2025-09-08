 

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
 
url = "https://raw.githubusercontent.com/dD2405/Twitter_Sentiment_Analysis/master/train.csv"
df = pd.read_csv(url)

# Use first 2000 rows for speed
df = df.head(2000)

print("Dataset Sample:")
print(df.head())

# 2. Features and labels
X = df['tweet']      
y = df['label']       

 
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

 
vectorizer = CountVectorizer(stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

 
model = MultinomialNB()
model.fit(X_train_vec, y_train)

 
y_pred = model.predict(X_test_vec)

 
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", round(accuracy*100, 2), "%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

 
test_tweet = ["I love using Python for Data Science!"]
test_vec = vectorizer.transform(test_tweet)
prediction = model.predict(test_vec)
print("\nTest Tweet Sentiment Prediction (1=positive, 0=negative):", prediction[0])
