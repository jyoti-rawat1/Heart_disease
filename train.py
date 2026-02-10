# =============================
# Heart Disease Full Pipeline
# Train & Test Evaluation + Metrics + Save Models
# =============================

# -----------------------------
# Import Libraries
# -----------------------------
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, mean_absolute_error

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("data/heart.csv")
df.dropna(inplace=True)

# -----------------------------
# Exploratory Data Analysis (EDA)
# -----------------------------
sns.countplot(x="target", data=df)
plt.title("Target Count")
plt.show()

df["target"].value_counts().plot.pie(
    autopct="%1.1f%%",
    labels=["No Disease","Disease"]
)
plt.title("Target Distribution")
plt.show()

# -----------------------------
# Outlier Removal (IQR Method)
# -----------------------------
for col in ['age','trestbps','chol','thalach','oldpeak']:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    df = df[(df[col] >= Q1 - 1.5*IQR) & (df[col] <= Q3 + 1.5*IQR)]

# -----------------------------
# Features & Target
# -----------------------------
X = df.drop("target", axis=1)
y = df["target"]

# -----------------------------
# Feature Selection (Top 10)
# -----------------------------
selector = SelectKBest(chi2, k=10)
X_selected = selector.fit_transform(X, y)

# -----------------------------
# Feature Scaling
# -----------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_selected)

# -----------------------------
# Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------
# Initialize Models
# -----------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "SVC": SVC(probability=True),
    "KNN": KNeighborsClassifier(n_neighbors=7),
    "XGBoost": XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, eval_metric="logloss")
}

best_model = None
best_acc = 0

# -----------------------------
# Train & Evaluate Each Model
# -----------------------------
for name, model in models.items():
    print("\n======================================")
    print(f"Training Model: {name}")

    # Train
    model.fit(X_train, y_train)

    # Predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # Probabilities for ROC-AUC
    y_train_proba = model.predict_proba(X_train)[:,1] if hasattr(model, "predict_proba") else None
    y_test_proba = model.predict_proba(X_test)[:,1] if hasattr(model, "predict_proba") else None

    # -----------------------------
    # Training Metrics
    # -----------------------------
    train_acc = accuracy_score(y_train, y_train_pred)
    train_mae = mean_absolute_error(y_train, y_train_pred)
    train_cm = confusion_matrix(y_train, y_train_pred)
    train_roc = roc_auc_score(y_train, y_train_proba) if y_train_proba is not None else "N/A"

    print("\n-- Training Metrics --")
    print("Accuracy:", round(train_acc, 4))
    print("MAE:", round(train_mae, 4))
    print("ROC-AUC:", train_roc)
    print("Confusion Matrix:\n", train_cm)

    # -----------------------------
    # Testing Metrics
    # -----------------------------
    test_acc = accuracy_score(y_test, y_test_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    test_cm = confusion_matrix(y_test, y_test_pred)
    test_roc = roc_auc_score(y_test, y_test_proba) if y_test_proba is not None else "N/A"

    print("\n-- Testing Metrics --")
    print("Accuracy:", round(test_acc, 4))
    print("MAE:", round(test_mae, 4))
    print("ROC-AUC:", test_roc)
    print("Confusion Matrix:\n", test_cm)

    print("\nClassification Report (Test Set):")
    print(classification_report(y_test, y_test_pred))

    # -----------------------------
    # Confusion Matrix Heatmaps
    # -----------------------------
    plt.figure(figsize=(5,4))
    sns.heatmap(train_cm, annot=True, fmt="d", cmap="Greens",
                xticklabels=["No Disease","Disease"],
                yticklabels=["No Disease","Disease"])
    plt.title(f"{name} - Train Confusion Matrix")
    plt.show()

    plt.figure(figsize=(5,4))
    sns.heatmap(test_cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Disease","Disease"],
                yticklabels=["No Disease","Disease"])
    plt.title(f"{name} - Test Confusion Matrix")
    plt.show()

    # -----------------------------
    # Track Best Model (Based on Test Accuracy)
    # -----------------------------
    if test_acc > best_acc:
        best_acc = test_acc
        best_model = model

# -----------------------------
# Save Best Model, Scaler & Selector
# -----------------------------
joblib.dump(best_model, "heart_disease_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(selector, "selector.pkl")

print("\n✅ Model, Scaler & Selector Saved")
print("Best Test Accuracy:", round(best_acc, 4))
