import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report

st.title("Drug Response Classification Project")

st.markdown("""
**Dataset used:** `data/drug_dataset.csv`
""")

# Directly load the reference database (no upload)
try:
    df = pd.read_csv('data/drug_dataset.csv')
except Exception:
    st.error("Could not find drug_dataset.csv in data/ folder.")
    st.stop()

st.subheader("Data Preview")
st.write(df.head())

st.subheader("Dataset Info")
buffer = io.StringIO()
df.info(buf=buffer)
st.text(buffer.getvalue())
st.write(df.describe())

# Missing and duplicate handling
st.write("Missing Values:", dict(df.isnull().sum()))
st.write("Duplicate Rows:", df.duplicated().sum())
if st.button("Drop Missing/Duplicates"):
    df = df.drop_duplicates()
    df = df.dropna()
    st.success("Cleaned missing/duplicate rows.")

# Categorical encoding
st.subheader("Explore Categorical Columns")
categorical_cols = df.select_dtypes(include='object').columns.tolist()
st.write({col: df[col].unique() for col in categorical_cols})

le_dict = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = le

st.subheader("Correlation Heatmap")
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(), annot=True, cmap="Blues")
st.pyplot(plt)

st.subheader("Feature Scaling")
num_cols = df.select_dtypes(include=['int64','float64']).columns.tolist()
if 'Drug' in num_cols: num_cols.remove('Drug')

scaler = StandardScaler()
df[num_cols] = scaler.fit_transform(df[num_cols])
st.write(df.head())

st.subheader("Train-Test Split")
test_size = st.slider("Test size fraction", 0.1, 0.5, 0.2, step=0.05)
X = df.drop('Drug', axis=1)
y = df['Drug']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
st.write(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

# Model selection
st.subheader("Model Selection and Training")
models = {
    "Logistic Regression": LogisticRegression(max_iter=500),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "KNN": KNeighborsClassifier(),
    "SVM": SVC(),
    "Naive Bayes": GaussianNB(),
    "AdaBoost": AdaBoostClassifier()
}
model_names = list(models.keys())
selected_models = st.multiselect("Select Models to Train", model_names, default=model_names)

results = []
if st.button("Train & Evaluate"):
    for name in selected_models:
        model = models[name]
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='macro')
        rec = recall_score(y_test, y_pred, average='macro')
        results.append({
            "Model": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec
        })
        st.write(f"**{name} Confusion Matrix**")
        st.write(confusion_matrix(y_test, y_pred))
        st.write(classification_report(y_test, y_pred))
    results_df = pd.DataFrame(results)
    st.subheader("Model Performance")
    st.write(results_df)
    st.bar_chart(results_df.set_index('Model')[['Accuracy','Precision','Recall']])
