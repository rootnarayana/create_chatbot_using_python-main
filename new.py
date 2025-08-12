import random
import json
import pickle
import numpy as np
import tensorflow as tf
import nltk
from nltk.stem import WordNetLemmatizer
import re
import os

INPUT_FILE = "indian_gk_chatbot_large.json"
OUTPUT_MODEL = "chatbot_model.h5"
WORDS_FILE = "words.pkl"
CLASSES_FILE = "classes.pkl"
nltk.download('punkt')
nltk.download('wordnet')

def clean_tag(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:60]

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    intents = json.load(f)

lemmatizer = WordNetLemmatizer()
words = []
classes = []
documents = []
ignore_chars = ['?', '!', '.', ',']

for intent in intents['intents']:
    for pattern in intent['patterns']:
        word_list = nltk.word_tokenize(pattern)
        words.extend(word_list)
        documents.append((word_list, intent['tag']))
        if intent['tag'] not in classes:
            classes.append(intent['tag'])

words = [lemmatizer.lemmatize(w.lower()) for w in words if w not in ignore_chars]
words = sorted(set(words))
classes = sorted(set(classes))

pickle.dump(words, open(WORDS_FILE, 'wb'))
pickle.dump(classes, open(CLASSES_FILE, 'wb'))

training = []
output_empty = [0] * len(classes)

for doc in documents:
    bag = []
    pattern_words = [lemmatizer.lemmatize(word.lower()) for word in doc[0]]
    bag = [1 if word in pattern_words else 0 for word in words]
    
    output_row = list(output_empty)
    output_row[classes.index(doc[1])] = 1
    training.append(bag + output_row)

random.shuffle(training)
training = np.array(training, dtype=np.float32)

train_x = training[:, :len(words)]
train_y = training[:, len(words):]

model = tf.keras.Sequential([
    tf.keras.layers.Dense(128, input_shape=(len(train_x[0]),), activation='relu'),
    tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Dense(len(train_y[0]), activation='softmax')
])

optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)

model.compile(loss='categorical_crossentropy', optimizer=optimizer, metrics=['accuracy'])

early_stop = tf.keras.callbacks.EarlyStopping(monitor='loss', patience=10)

hist = model.fit(train_x, train_y, epochs=300, batch_size=8, verbose=1, callbacks=[early_stop])
model.save(OUTPUT_MODEL)

print("✅ Training complete. Model saved.")
