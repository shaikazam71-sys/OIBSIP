import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

# ---------------------------------------------------------
# 1. Load Data (Red, White, or Combined)
# ---------------------------------------------------------
# Option A: Local CSVs (note semicolon separator in standard UCI CSVs)
# red = pd.read_csv("winequality-red.csv", sep=";")
# white = pd.read_csv("winequality-white.csv", sep=";")
# red["wine_type"] = "red"
# white["wine_type"] = "white"
# df = pd.concat([red, white], ignore_index=True)

# Option B: Fetch directly via ucimlrepo if installed (id=186)
from ucimlrepo import fetch_ucirepo

wine_quality = fetch_ucirepo(id=186)
df = wine_quality.data.features.copy()
df["quality"] = wine_quality.data.targets["quality"]

print("Shape:", df.shape)
print("Missing values:\n", df.isna().sum())
print("\nRaw quality score distribution:\n", df["quality"].value_counts().sort_index())

# ---------------------------------------------------------
# 2. Class Distribution & Binning (Binary or 3-Class)
# ---------------------------------------------------------
target_mode = "3class"  # change to "binary" to compare binary classification

if target_mode == "binary":
    df["target"] = (df["quality"] >= 7).astype(int)
    class_names = ["Not Good (<7)", "Good (>=7)"]
else:
    def map_3class(q):
        if q <= 5:
            return 0  # Low
        elif q == 6:
            return 1  # Medium
        return 2      # High

    df["target"] = df["quality"].apply(map_3class)
    class_names = ["Low (<=5)", "Medium (6)", "High (>=7)"]

print("\nBinned target distribution:\n", df["target"].value_counts().sort_index())
print("\nBinned target proportions:\n", df["target"].value_counts(normalize=True).sort_index().round(4))

# Plot raw vs binned class distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.countplot(data=df, x="quality", ax=axes[0], palette="viridis")
axes[0].set_title("Raw Quality Score Distribution")

sns.countplot(data=df, x="target", ax=axes[1], palette="magma")
axes[1].set_xticks(range(len(class_names)))
axes[1].set_xticklabels(class_names)
axes[1].set_title(f"Binned Target Distribution ({target_mode})")
plt.tight_layout()
plt.savefig("class_distribution.png", dpi=150)
plt.show()

# ---------------------------------------------------------
# 3. Feature Distributions & Correlation Heatmap
# ---------------------------------------------------------
numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in ["quality", "target"]]

df[numeric_cols].hist(bins=25, figsize=(15, 10), layout=(4, 3), edgecolor="black")
plt.suptitle("Physicochemical Feature Distributions", y=1.01)
plt.tight_layout()
plt.savefig("feature_distributions.png", dpi=150)
plt.show()

plt.figure(figsize=(11, 8))
corr = df[numeric_cols + ["quality", "target"]].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Feature & Target Correlation Matrix")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=150)
plt.show()

# ---------------------------------------------------------
# 4. Stratified Train / Test Split
# ---------------------------------------------------------
X = df[numeric_cols]
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------------------------------------------------
# 5. Train Random Forest, SGD, and SVC
# ---------------------------------------------------------
models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=200, random_state=42, class_weight="balanced_subsample", n_jobs=-1
    ),
    "SGD Classifier": make_pipeline(
        StandardScaler(),
        SGDClassifier(loss="log_loss", max_iter=1000, tol=1e-3, random_state=42, class_weight="balanced")
    ),
    "SVC (RBF)": make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", random_state=42)
    ),
}

comparison_rows = []
fitted_models = {}

for name, clf in models.items():
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    fitted_models[name] = (clf, y_pred)

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    weighted_f1 = f1_score(y_test, y_pred, average="weighted")
    cm = confusion_matrix(y_test, y_pred)
    report_str = classification_report(y_test, y_pred, target_names=class_names, digits=3, zero_division=0)

    comparison_rows.append({
        "Model": name,
        "Accuracy": round(acc, 4),
        "Macro F1": round(macro_f1, 4),
        "Weighted F1": round(weighted_f1, 4),
        "Confusion Matrix": cm.tolist(),
    })

    print("=" * 60)
    print(f"Model: {name}")
    print(f"Accuracy: {acc:.4f} | Macro F1: {macro_f1:.4f} | Weighted F1: {weighted_f1:.4f}")
    print("Confusion Matrix:\n", cm)
    print("Classification Report:\n", report_str)

comparison_df = pd.DataFrame(comparison_rows)
print("\n=== Side-by-Side Comparison Summary ===")
print(comparison_df[["Model", "Accuracy", "Macro F1", "Weighted F1", "Confusion Matrix"]].to_markdown(index=False))

# Plot Confusion Matrices side-by-side
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (name, (_, y_pred)) in zip(axes, fitted_models.items()):
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_title(f"{name}\n(Acc: {accuracy_score(y_test, y_pred):.3f})")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150)
plt.show()

# ---------------------------------------------------------
# 6. Random Forest Feature Importance Plot
# ---------------------------------------------------------
rf_model, _ = fitted_models["Random Forest"]
importances = pd.Series(rf_model.feature_importances_, index=numeric_cols).sort_values(ascending=True)

plt.figure(figsize=(8, 5))
importances.plot(kind="barh", color="teal")
plt.title("Random Forest Feature Importance (Wine Quality)")
plt.xlabel("Mean Decrease in Impurity")
plt.tight_layout()
plt.savefig("rf_feature_importance.png", dpi=150)
plt.show()