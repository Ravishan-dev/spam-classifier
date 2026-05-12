import math 

message = input("Enter your message : ")

data = ["free", "win", "claim", "click-now"]

vector = []

for word in data:
    
    if word in message:
        vector.append(1)
    else:
        vector.append(0)

weight1 = 0.2
weight2 = 0.3
weight3 = 0.4
weight4 = 0.7

bias = -1

ws = (vector[0] * weight1) + (vector[1] * weight2) + (vector[2] * weight3) + (vector[3] * weight4) + bias

af = 1 / (1 + math.exp(-ws))

if af >= 0.5:
    print("Spam")
else:
    print("Ham")

