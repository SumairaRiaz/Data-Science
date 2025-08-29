from textblob import TextBlob
import matplotlib.pyplot as plt

def analyze_sentiment(text):
    blob = TextBlob(text)
    return blob.sentiment.polarity

def get_label(polarity):
    if polarity > 0.2:
        return "Positive 😊"
    elif polarity < -0.2:
        return "Negative 😞"
    else:
        return "Neutral 😐"

text = input("Enter a sentence to analyze: ")
polarity = analyze_sentiment(text)
label = get_label(polarity)

print(f"Sentiment: {label} (Polarity: {polarity})")