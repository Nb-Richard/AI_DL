from sklearn.neural_network import MLPClassifier, X_train, X_test, y_train, y_test_labels
import matplotlib.pyplot as plt
import time

# =============================================
# EXERCISE 5.1 - Detect Overfitting
# Test multiple architectures
# =============================================

architectures = [
    # TODO: add at least 3 architectures such as:
    # [2, 8, 3],
    # [2, 32, 3],
    # [2, 64, 32, 3],
]

results = {}

for arch in architectures:
    print(f"\nTesting architecture: {arch}")
    model = MLPClassifier(hidden_layer_sizes=tuple(arch), activation="relu", learning_rate_init=0.05, max_iter=100)

    start = time.time()
    losses = model.fit(X_train, y_train, epochs=100, verbose=False)
    duration = time.time() - start

    y_pred = model.predict(X_test)
    acc = (y_pred == y_test_labels).mean()

    results[str(arch)] = (losses, acc, duration)

plt.figure(figsize=(10, 6))
for arch, (losses, acc, _) in results.items():
    plt.plot(losses, label=f"{arch} (acc={acc:.2f})")

plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Exercise 5.1: Overfitting Analysis")
plt.legend()
plt.grid(True)
plt.show()
