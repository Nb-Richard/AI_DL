from sklearn.neural_network import MLPClassifier, X_train, X_test, y_train, y_test_labels
import matplotlib.pyplot as plt
import time

# =============================================
# EXERCISE 5.2 - Explore different learning rates
# =============================================

learning_rates = [
    # TODO: add values such as:
    # 0.0005, 0.001, 0.01, 0.05, 0.1
]

results = {}

for lr in learning_rates:
    print(f"\nTesting learning rate: {lr}")
    model = MLPClassifier(hidden_layer_sizes=(2, 16, 16, 3), activation="relu", learning_rate_init=lr, max_iter=100)

    start = time.time()
    losses = model.fit(X_train, y_train, epochs=100, verbose=False)
    duration = time.time() - start

    y_pred = model.predict(X_test)
    acc = (y_pred == y_test_labels).mean()

    results[lr] = (losses, acc, duration)

plt.figure(figsize=(10, 6))
for lr, (losses, acc, _) in results.items():
    plt.plot(losses, label=f"lr={lr} (acc={acc:.2f})")

plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Exercise 5.2: Learning Rate Comparison")
plt.legend()
plt.grid(True)
plt.show()
