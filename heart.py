# decision_tree_random_forest.py

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import os

# ============================
# 1. Load Dataset
# ============================

# If you have heart.csv from Kaggle in same folder, it will load that, else use sklearn's iris dataset
if os.path.exists("heart.csv"):
    df = pd.read_csv("heart.csv")
    X = df.drop("target", axis=1)
    y = df["target"]
    feature_names = X.columns
    class_names = ["No Disease", "Disease"]
else:
    from sklearn.datasets import load_iris
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = iris.target
    feature_names = iris.feature_names
    class_names = iris.target_names

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ============================
# 2. Decision Tree Model
# ============================
dt_model = DecisionTreeClassifier(max_depth=4, random_state=42)  # Limit depth to avoid overfitting
dt_model.fit(X_train, y_train)

y_pred_dt = dt_model.predict(X_test)
print("\nDecision Tree Accuracy:", accuracy_score(y_test, y_pred_dt))
print("Decision Tree Classification Report:\n", classification_report(y_test, y_pred_dt))

# Visualize Decision Tree
plt.figure(figsize=(15, 8))
plot_tree(dt_model, feature_names=feature_names, class_names=class_names, filled=True)
plt.title("Decision Tree Visualization", fontsize=16)
plt.show()

# ============================
# 3. Random Forest Model
# ============================
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)
print("\nRandom Forest Accuracy:", accuracy_score(y_test, y_pred_rf))
print("Random Forest Classification Report:\n", classification_report(y_test, y_pred_rf))

# ============================
# 4. Feature Importance (Random Forest)
# ============================
importances = pd.Series(rf_model.feature_importances_, index=feature_names)
importances.sort_values().plot(kind='barh', color="teal")
plt.title("Feature Importance (Random Forest)")
plt.xlabel("Importance")
plt.ylabel("Features")
plt.show()

# ============================
# 5. Cross-validation for Random Forest
# ============================
cv_scores = cross_val_score(rf_model, X, y, cv=5)
print("\nRandom Forest Cross-validation scores:", cv_scores)
print("Mean CV Score:", cv_scores.mean())
