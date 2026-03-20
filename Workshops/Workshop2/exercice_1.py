import numpy as np

# ==============================
# Example dataset
# ==============================
# Each row represents a mushroom instance.
# Columns: [Heavy, SmellsBad, HasSpots, SmoothSurface, Poisonous]
data = [
    ['No', 'No', 'No', 'No', 'No'],   # A
    ['No', 'No', 'Yes', 'No', 'No'],  # B
    ['Yes', 'Yes', 'No', 'Yes', 'No'],# C
    ['Yes', 'No', 'No', 'Yes', 'Yes'],# D
    ['No', 'Yes', 'Yes', 'No', 'Yes'],# E
    ['No', 'No', 'Yes', 'Yes', 'Yes'],# F
    ['No', 'No', 'No', 'Yes', 'Yes'], # G
    ['Yes', 'Yes', 'No', 'No', 'Yes'] # H
]

# Feature names
attributes = ['Heavy', 'SmellsBad', 'HasSpots', 'SmoothSurface']

# ==============================
# Helper functions
# ==============================

def convert_data(data):
    """
    QUESTION : Add function description
    """
    mapping = {'Yes': 1, 'No': 0}
    return np.array([[mapping[val] for val in row] for row in data])

def entropy(y):
    """
    QUESTION : Add function description
    QUESTION : What do Entropy measure ?
    """
    classes, counts = np.unique(y, return_counts=True)
    probs = counts / len(y)
    # ==============================
    # QUESTION : Why do we add + 1e-10 ?
    # ==============================
    return -np.sum(probs * np.log2(probs + 1e-10))  

def information_gain(X, y, feature_index):
    """
    QUESTION : Add function description
    QUESTION : How do calculate the information gain ?
    """
    values = np.unique(X[:, feature_index])
    weighted_entropy = 0

    for v in values:
        subset_y = y[X[:, feature_index] == v]
        weighted_entropy += (len(subset_y) / len(y)) * entropy(subset_y)

    return entropy(y) - weighted_entropy

def build_decision_tree(X, y, attributes):
    """
    QUESTION : Add function description
    """
    # ==============================
    # QUESTION : When do we execute this code ?
    # ==============================
    if len(np.unique(y)) == 1:
        return y[0]
    # ==============================
    # QUESTION : When do we execute this code ?
    # ==============================
    if len(attributes) == 0:
        return np.bincount(y).argmax()
    
    # ==============================
    # QUESTION : What are we computing here ?
    # ==============================
    gains = [information_gain(X, y, i) for i in range(X.shape[1])]
    best_feature_index = np.argmax(gains)
    best_feature = attributes[best_feature_index]

    # ==============================
    # QUESTION : What do the variable tree contain ?
    # ==============================
    tree = {best_feature: {}}

    # ==============================
    # QUESTION : What are we splitting here ?
    # ==============================
    values = np.unique(X[:, best_feature_index])
    for v in values:
        subset_X = X[X[:, best_feature_index] == v]
        subset_y = y[X[:, best_feature_index] == v]
        # ==============================
        # QUESTION : What are we removing (or keeping) here ?
        # ==============================
        remaining_attributes = [attr for i, attr in enumerate(attributes) if i != best_feature_index]

        subtree = build_decision_tree(
            subset_X[:, [i for i in range(X.shape[1]) if i != best_feature_index]],
            subset_y,
            remaining_attributes
        )
        tree[best_feature][v] = subtree

    return tree

def predict(tree, instance):
    """
    Add function description
    """
    # ==============================
    # QUESTION : When do we execute this code ?
    # ==============================
    if not isinstance(tree, dict):
        return tree
    # ==============================
    # QUESTION : What attribute are we getting here ?
    # ==============================
    attribute = list(tree.keys())[0]
    attribute_value = instance[attributes.index(attribute)]

    # ==============================
    # QUESTION : What are we doing here ?
    # ==============================
    subtree = tree[attribute].get(attribute_value, None)

    # ==============================
    # QUESTION : When do we execute this ?
    # ==============================
    if subtree is None:
        return None
    
    return predict(subtree, instance)

# ==============================
# QUESTION : What phase is this ?
# ==============================
X = convert_data(data)[:, :-1]  # Features
y = convert_data(data)[:, -1]   # Labels (Poisonous or not)

tree = build_decision_tree(X, y, attributes)
print("Decision Tree built:\n", tree)

# ==============================
# QUESTION : What phase is this ?
# ==============================
test_data = [
    ['Yes', 'Yes', 'Yes', 'Yes'],  # U
    ['No', 'Yes', 'No', 'Yes'],    # V
    ['Yes', 'Yes', 'No', 'No'],    # W
]

test_X = convert_data(test_data)

for i, instance in enumerate(test_X):
    pred = predict(tree, instance)
    label = "Poisonous" if pred == 1 else "Not poisonous"
    print(f"Prediction for instance {chr(85 + i)}: {label}")
