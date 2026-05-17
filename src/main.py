import numpy as np
import string
import pandas as pd

mail = input("Enter Your Message : ")
df = pd.read_csv("../data/spam.csv", encoding='latin-1')

messages = df["v2"]
labels = df["v1"]

#Training Data
data = []

for i in range(len(messages)):

    message = str(messages[i])

    if labels[i] == 'spam':
        label = 1
    else:
        label = 0

    data.append([message, label])

#Hyprparameters
lerning_rate = 0.1
epoches = 10000

vocabulary = []

#Torkenizing and Slicing text
def tokenizer(text):
    text = text.lower()

    for p in string.punctuation:
        text = text.replace(p, "")

    return text.split()


#Buid Vocabulary
for message, label in data:
    words = tokenizer(message)

    for word in words:
        if word not in vocabulary:
            vocabulary.append(word)

#Vectorize Text 
def vect_mail(message):
    words = tokenizer(message)

    vector = []

    for vocab_word in vocabulary:
        count = words.count(vocab_word)
        vector.append(count)

    return np.array(vector)

x_train = []
y_train = []

#Return each data set as an Array
for message, label in data:
    x_train.append(vect_mail(message))
    y_train.append(label)

x_train = np.array(x_train)
y_train = np.array(y_train)


#Setting up random weights and bias
weights = np.random.randn(len(vocabulary))
bias = np.random.randn()

#Activation Function
def sigmoid(weighted_sum):
    weighted_sum = np.clip(weighted_sum, -500, 500)
    return 1 / (1 + np.exp(-weighted_sum))

#Training Loop
for epoch in range(epoches):
   
    for i in range(len(x_train)):        
        z = np.dot(x_train[i], weights) + bias       
        prediction = sigmoid(z)

        error = prediction - y_train[i]
        weights -= lerning_rate * error * x_train[i]
        bias -= lerning_rate * error
  
def predict(message):
    vector = vect_mail(message)

    weighted_sum = np.dot(vector, weights) + bias

    prediction = sigmoid(weighted_sum)

    if prediction >= 0.5:
        print("Spam")
    else:
        print("Ham")

    print("Posibillity : " +str(prediction))

predict(mail)
