# car_decision_tree.py
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib

# Create outputs folder
OUT = "outputs"
os.makedirs(OUT, exist_ok=True)

CSV = "car_evaluation.csv"

# --- Load CSV (handles files with or without header) ---
def load_car_csv(path):
    df_try = pd.read_csv(path)
    # If it looks like it already has 7 columns including 'class', use it; else re-read with names
    if ('class' in df_try.columns) or (len(df_try.columns) == 7):
        if 'class' not in df_try.columns:
            df_try.columns = ['buying','maint','doors','persons','lug_boot','safety','class']
        return df_try
    else:
        colnames = ['buying','maint','doors','persons','lug_boot','safety','class']
        df = pd.read_csv(path, header=None, names=colnames)
        return df

df = load_car_csv(CSV)

# --- Quick checks & save to outputs/log.txt ---
with open(os.path.join(OUT, "log.txt"), "w") as log:
    log.write("Dataset head:\n")
    log.write(df.head().to_string() + "\n\n")
    log.write("Dataset info:\n")
    df.info(buf=log)
    log.write("\n\nClass distribution:\n")
    log.write(df['class'].value_counts().to_string())
print("Data loaded. Shape:", df.shape)

# --- EDA: plots saved to outputs/ ---
plt.figure(figsize=(8,5))
sns.countplot(x='class', data=df)
plt.title("Class Distribution")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "class_distribution.png"))
plt.close()

plt.figure(figsize=(8,5))
sns.countplot(x='safety', hue='class', data=df)
plt.title("Safety vs Class")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "safety_vs_class.png"))
plt.close()

plt.figure(figsize=(8,5))
sns.countplot(x='buying', hue='class', data=df)
plt.title("Buying Price vs Class")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "buying_vs_class.png"))
plt.close()

# --- Encode categorical features (LabelEncoder) ---
df_enc = df.copy()
encoders = {}
for col in df_enc.columns:
    le = LabelEncoder()
    df_enc[col] = le.fit_transform(df_enc[col])
    encoders[col] = le

# Save encoding mapping for 'class'
class_mapping = dict(enumerate(encoders['class'].classes_))
pd.Series(class_mapping).to_csv(os.path.join(OUT, "class_mapping.csv"))

# --- Prepare X and y ---
X = df_enc.drop('class', axis=1)
y = df_enc['class']

# --- Train-test split ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)

# --- Build Decision Tree with entropy (limit depth to avoid heavy overfitting) ---
clf = DecisionTreeClassifier(criterion='entropy', max_depth=5, random_state=42)
clf.fit(X_train, y_train)

# Save model
joblib.dump(clf, os.path.join(OUT, "decision_tree_model.joblib"))

# --- Predictions & metrics ---
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred, target_names=list(encoders['class'].classes_))
print("Accuracy:", acc)
print("\nClassification Report:\n", report)

print(df.head())


# Save classification report and accuracy
with open(os.path.join(OUT, "classification_report.txt"), "w") as f:
    f.write(f"Accuracy: {acc}\n\n")
    f.write(report)

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d',
            xticklabels=encoders['class'].classes_,
            yticklabels=encoders['class'].classes_)
plt.title("Confusion Matrix")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "confusion_matrix.png"))
plt.close()

# Decision tree visualization
plt.figure(figsize=(20,10))
plot_tree(clf, feature_names=X.columns, class_names=list(encoders['class'].classes_), filled=True, rounded=True)
plt.title("Decision Tree (entropy, max_depth=5)")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "decision_tree.png"))
plt.close()

# Feature importances
fi = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False)
fi.to_csv(os.path.join(OUT, "feature_importance.csv"))
plt.figure(figsize=(8,4))
fi.plot(kind='bar')
plt.title("Feature Importances")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "feature_importance.png"))
plt.close()

print("All outputs saved to the 'outputs' folder.")
