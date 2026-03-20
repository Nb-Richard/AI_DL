from sklearn.neural_network import MLPClassifier, X_train, X_test, y_train, y_test_labels
import matplotlib.pyplot as plt
import time

# =============================================
# EXERCISE 5.3 - Deep vs Wide networks
# =============================================

architectures = [
    [2, 8, 3],
    # TODO: add one wide model
    # TODO: add one deep model
]

results = {}

for arch in architectures:
    model = MLPClassifier(layers=arch, activation="relu", lr=0.05, task="multiclass")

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
plt.title("Exercise 5.3: Deep vs Wide Networks")
plt.legend()
plt.grid(True)
plt.show()
