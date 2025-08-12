import random
import json
import pickle
import numpy as np
import nltk

from nltk.stem import WordNetLemmatizer
from keras.models import load_model

lemmatizer = WordNetLemmatizer()

intents = json.loads(open('indian_gk_chatbot_large.json').read()) 

words = pickle.load(open('words.pkl', 'rb'))
classes = pickle.load(open('classes.pkl', 'rb'))
model = load_model('chatbot_model.h5')

def clean_up_sentence(sentence):
    sentence_words = nltk.word_tokenize(sentence)
    return [lemmatizer.lemmatize(word.lower()) for word in sentence_words]

def bag_of_words(sentence):
    sentence_words = clean_up_sentence(sentence)
    bag = [1 if word in sentence_words else 0 for word in words]
    return np.array(bag)

def predict_class(sentence):
    bow = bag_of_words(sentence)
    res = model.predict(np.array([bow]), verbose=0)[0]

    ERROR_THRESHOLD = 0.01  
    results = [[i, r] for i, r in enumerate(res) if r > ERROR_THRESHOLD]
    results.sort(key=lambda x: x[1], reverse=True)

    if not results:
        return [{'intent': 'fallback', 'probability': '1.0'}]

    return [{'intent': classes[r[0]], 'probability': str(r[1])} for r in results]

def get_response(intents_list, intents_json):
    tag = intents_list[0]['intent']

    if tag == 'fallback':
        return "🤔 I couldn't understand that. Can you rephrase your question?"

    for intent in intents_json['intents']:
        if intent['tag'] == tag:
            return random.choice(intent['responses'])

    return "I'm not sure how to respond to that."

print("✅ GO! Indian GK Chatbot is running!")
print("📝 Type 'quit' or 'exit' to stop the bot.\n")

while True:
    message = input("🧑 You: ").strip()
    if message.lower() in ["quit", "exit", "stop"]:
        print("🤖 Bot: Goodbye! Have a great day!")
        break

    if not message:
        print("🤖 Bot: Please enter a question.")
        continue

    predictions = predict_class(message)
    response = get_response(predictions, intents)
    print("🤖 Bot:", response)
