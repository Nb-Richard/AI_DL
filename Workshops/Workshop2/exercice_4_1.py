import numpy as np

# Simple Data : AND Boolean function
X = np.array([[0,0],[0,1],[1,0],[1,1]]) #TODO you can try other boolean functions
y = np.array([[0],[0],[0],[1]])

# Weight intitialization
W = np.random.randn(2,1)
b = np.zeros((1,))

# Activation function (sigmoid)
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Simple training
lr = #TODO try different values here and see the difference
nb_epoch = #TODO try different values here and see the difference
for epoch in range(nb_epoch):
    z = X @ W + b
    y_pred = sigmoid(z)
    
    # error
    error = y_pred - y
    loss = np.mean(error**2)
    
    # back-propagation
    dW = X.T @ error / len(X)
    db = np.mean(error)
    
    W -= lr * dW
    b -= lr * db

print("Final Prediction :", np.round(sigmoid(X @ W + b)))