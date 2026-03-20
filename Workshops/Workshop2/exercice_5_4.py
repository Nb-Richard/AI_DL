from sklearn.neural_network import MLPClassifier, X_train, X_test, y_train, y_test_labels
import matplotlib.pyplot as plt
import time

# =============================================
# EXERCISE 5.4 - Compare activation functions
# =============================================

activations = [
    # TODO: add "sigmoid"
    # TODO: add "relu"
]

results = {}

for act in activations:
    print(f"\nTesting activation: {act}")
    model = MLPClassifier(layers=[2, 16, 16, 3], activation=act, lr=0.05, task="multiclass")

    start = time.time()
    losses = model.fit(X_train, y_train, epochs=100, verbose=False)
    duration = time.time() - start

    y_pred = model.predict(X_test)
    acc = (y_pred == y_test_labels).mean()

    results[act] = (losses, acc, duration)

plt.figure(figsize=(10, 6))
for act, (losses, acc, _) in results.items():
    plt.plot(losses, label=f"{act} (acc={acc:.2f})")

plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Exercise 5.4: Activation Function Comparison")
plt.legend()
plt.grid(True)
plt.show()
