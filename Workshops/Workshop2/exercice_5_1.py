import numpy as np
import matplotlib.pyplot as plt
import time
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split

# =============================================
# Simple custom MLP
# =============================================

class MLP:
    def __init__(self, layers, activation="relu", lr=0.05, task="multiclass"):
        self.layers = layers
        self.activation_name = activation.lower()
        self.lr = lr
        self.task = task

        self.weights = []
        self.biases = []

        for i in range(len(layers) - 1):
            w = np.random.randn(layers[i], layers[i + 1]) * np.sqrt(2 / layers[i])
            b = np.zeros((1, layers[i + 1]))
            self.weights.append(w)
            self.biases.append(b)

    def activation(self, z):
        if self.activation_name == "sigmoid":
            return 1 / (1 + np.exp(-z))
        elif self.activation_name == "relu":
            return np.maximum(0, z)
        elif self.activation_name == "leakyrelu":
            return np.where(z > 0, z, 0.01 * z)
        else:
            raise ValueError(f"Unknown activation: {self.activation_name}")

    def activation_derivative(self, z):
        if self.activation_name == "sigmoid":
            s = 1 / (1 + np.exp(-z))
            return s * (1 - s)
        elif self.activation_name == "relu":
            return (z > 0).astype(float)
        elif self.activation_name == "leakyrelu":
            dz = np.ones_like(z)
            dz[z < 0] = 0.01
            return dz
        else:
            raise ValueError(f"Unknown activation: {self.activation_name}")

    def softmax(self, z):
        z = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def forward(self, X):
        activations = [X]
        zs = []

        a = X
        for i in range(len(self.weights) - 1):
            z = a @ self.weights[i] + self.biases[i]
            a = self.activation(z)
            zs.append(z)
            activations.append(a)

        z_out = a @ self.weights[-1] + self.biases[-1]
        y_hat = self.softmax(z_out)
        zs.append(z_out)
        activations.append(y_hat)

        return activations, zs

    def compute_loss(self, y_true, y_pred):
        eps = 1e-12
        y_pred = np.clip(y_pred, eps, 1 - eps)
        return -np.mean(np.sum(y_true * np.log(y_pred), axis=1))

    def fit(self, X, y, epochs=100, verbose=False):
        losses = []
        n = X.shape[0]

        for epoch in range(epochs):
            activations, zs = self.forward(X)
            y_pred = activations[-1]

            loss = self.compute_loss(y, y_pred)
            losses.append(loss)

            # output gradient for softmax + cross-entropy
            delta = (y_pred - y) / n

            grad_w = []
            grad_b = []

            # output layer
            dw = activations[-2].T @ delta
            db = np.sum(delta, axis=0, keepdims=True)
            grad_w.insert(0, dw)
            grad_b.insert(0, db)

            # hidden layers
            for i in range(len(self.weights) - 2, -1, -1):
                delta = (delta @ self.weights[i + 1].T) * self.activation_derivative(zs[i])
                dw = activations[i].T @ delta
                db = np.sum(delta, axis=0, keepdims=True)
                grad_w.insert(0, dw)
                grad_b.insert(0, db)

            # update
            for i in range(len(self.weights)):
                self.weights[i] -= self.lr * grad_w[i]
                self.biases[i] -= self.lr * grad_b[i]

            if verbose and epoch % 10 == 0:
                print(f"Epoch {epoch}: loss={loss:.4f}")

        return losses

    def predict(self, X):
        activations, _ = self.forward(X)
        return np.argmax(activations[-1], axis=1)


# =============================================
# Dataset
# =============================================

X, y_test_labels = make_blobs(
    n_samples=600,
    centers=3,
    n_features=2,
    cluster_std=2.0,
    random_state=42
)

X_train, X_test, y_train_labels, y_test_labels = train_test_split(
    X, y_test_labels, test_size=0.2, random_state=42
)

# one-hot encoding for training
num_classes = 3
y_train = np.eye(num_classes)[y_train_labels]

# =============================================
# EXERCISE 5.4 - Compare activation functions
# =============================================

activations = ["sigmoid", "relu", "leakyrelu"]
results = {}

for act in activations:
    print(f"\nTesting activation: {act}")
    model = MLP(layers=[2, 16, 16, 3], activation=act, lr=0.05, task="multiclass")

    start = time.time()
    losses = model.fit(X_train, y_train, epochs=100, verbose=False)
    duration = time.time() - start

    y_pred = model.predict(X_test)
    acc = (y_pred == y_test_labels).mean()

    results[act] = (losses, acc, duration)

    print(f"Accuracy: {acc:.4f}")
    print(f"Training time: {duration:.4f} s")
    print(f"Final loss: {losses[-1]:.4f}")

plt.figure(figsize=(10, 6))
for act, (losses, acc, _) in results.items():
    plt.plot(losses, label=f"{act} (acc={acc:.2f})")

plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Exercise 5.4: Activation Function Comparison")
plt.legend()
plt.grid(True)
plt.show()