import math
import random
import string


mail = input("Enter your message : ")

training_data = [
    ["win free iphone", 1.0],
    ["Limited offer click now", 1.0],
    ["claim now", 1.0],
    ["You won the mega prize", 1.0],

    ["how are you", 0.0],
    ["Did you complete your task", 0.0],
    ["You're Fired", 0.0],
    ["Please contact HR", 0.0]
]

#Hyprparameter
lerning_rate = 0.1
epoches = 1000

vocabulary = []

#Clean and tokenize text
def tokenize(text):
    text = text.lower()

    for p in string.punctuation:
        text = text.replace(p, "")

    return text.split()


#Build vocabulary
for message, label in training_data:
    words = tokenize(message)

    for word in words:
        if word not in vocabulary:
            vocabulary.append(word)

def vect_mail(message):
    words = tokenize(message)

    vector = []

    for vocab in vocabulary:
        if vocab in words:
            vector.append(1)
        else:
            vector.append(0)

    return vector


x_train = []
y_train = []

for message, label in training_data:
    x_train.append(vect_mail(message))
    y_train.append(label)

#Initialize random weights and bias between -0.1 - 0.1
weights = [random.uniform(-0.1, 0.1) for _ in range(len(vocabulary))]
bias = random.uniform(-0.1, 0.1)

#Sigmoid activation
def sigmoid(value):
    value = max(-500, min(500, value))
    return 1 / (1 + math.exp(-value))

#Train loop
for epoch in range(epoches):
    combined = list(zip(x_train, y_train))

    for message, label in combined:
        for j in range(len(message)):
            weighted_sum = message[j] * weights[j] + bias
            
            prediction = sigmoid(weighted_sum)

            error = prediction - label

            weights[j] += lerning_rate * error * message[j]
            bias += lerning_rate * error

            print("Updated Weight" + str(weights[j]))
            print("")
            print("Updated Bias" + str(bias))

mail_vector = vect_mail(mail)

weighted_sum = bias

for j in range(len(weights)):
    weighted_sum += mail_vector[j] * weights[j]

prediction = sigmoid(weighted_sum)

print("\nSpam Probability:", prediction)

if prediction >= 0.5:
    print("Prediction: Spam")
else:
    print("Prediction: Not Spam")
