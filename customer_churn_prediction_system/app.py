import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import warnings

warnings.filterwarnings('ignore')

st.set_page_config(page_title="Customer Churn Prediction", layout="wide")

st.title("Customer Churn Prediction System")
st.markdown("Upload your Customer Churn dataset to run an end-to-end Machine Learning pipeline.")

# --- STEP 1: DATA COLLECTION ---
st.header("1. Data Collection")
uploaded_file = st.file_uploader("Upload your Customer Churn CSV dataset", type=["csv"])

if uploaded_file is None:
    st.info("Please upload a CSV file to proceed. Ensure it has a target column indicating churn.")
    st.stop()

# Read the uploaded dataset
df = pd.read_csv(uploaded_file)
st.write(f"Dataset Preview ({df.shape[0]} rows, {df.shape[1]} columns):")
st.dataframe(df)

# Let user select the target column
if 'Churn' in df.columns:
    default_target = df.columns.tolist().index('Churn')
elif 'churn' in df.columns:
    default_target = df.columns.tolist().index('churn')
else:
    default_target = len(df.columns) - 1

target_col = st.selectbox("Select the Target Column (e.g., Churn):", options=df.columns, index=default_target)

# --- STEP 2: DATA PREPROCESSING ---
st.header("2. Data Preprocessing")

# Drop ID-like columns (high cardinality strings)
potential_id_cols = [col for col in df.columns if (df[col].nunique() == len(df) and df[col].dtype == 'object') or 'id' in col.lower()]
if potential_id_cols:
    st.write(f"Automatically dropping ID columns: `{potential_id_cols}`")
    df = df.drop(columns=potential_id_cols)

# Handle TotalCharges in Kaggle dataset which is sometimes parsed as string due to spaces
for col in df.columns:
    if df[col].dtype == 'object':
        try:
            # Attempt to convert to numeric, coercing errors to NaN
            temp = pd.to_numeric(df[col].replace([' ', ''], np.nan), errors='coerce')
            if temp.notna().sum() > len(df) * 0.5: # If majority are numbers
                df[col] = temp
        except:
            pass

# Separate features and target
X_raw = df.drop(columns=[target_col])
y_raw = df[target_col]

# Handle Missing Values
numeric_cols = X_raw.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_cols = X_raw.select_dtypes(include=['object', 'category']).columns.tolist()

for col in numeric_cols:
    X_raw[col].fillna(X_raw[col].median(), inplace=True)
for col in categorical_cols:
    X_raw[col].fillna(X_raw[col].mode()[0], inplace=True)

# Encode Target
le_target = LabelEncoder()
y = le_target.fit_transform(y_raw.astype(str))
mapping_str = ", ".join([f"'{k}' ➔ {int(v)}" for k, v in zip(le_target.classes_, le_target.transform(le_target.classes_))])
st.write(f"Target variable `{target_col}` mapped to: **{mapping_str}**")

# Encode Categorical Features
X = pd.get_dummies(X_raw, columns=categorical_cols, drop_first=True)

st.write(f"Processed Features Preview ({X.shape[0]} rows, {X.shape[1]} columns):")
st.dataframe(X)

# --- STEP 3: EXPLORATORY DATA ANALYSIS (EDA) ---
st.header("3. Exploratory Data Analysis (EDA)")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Target Distribution")
    fig, ax = plt.subplots(figsize=(6,4))
    sns.countplot(x=y_raw, palette='viridis', ax=ax)
    ax.set_title(f"Distribution of {target_col}")
    st.pyplot(fig)

with col2:
    if len(numeric_cols) > 0:
        st.subheader("Correlation Heatmap (Numeric Features)")
        fig, ax = plt.subplots(figsize=(8,6))
        corr = X_raw[numeric_cols].corr()
        sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", ax=ax)
        st.pyplot(fig)
    else:
        st.write("No numeric features to compute correlation.")

if len(numeric_cols) >= 1:
    st.subheader("Numeric Feature Boxplots by Target")
    plot_cols = st.columns(min(3, len(numeric_cols)))
    for i, col in enumerate(numeric_cols[:6]): # Limit to first 6 numeric cols for UI
        with plot_cols[i % len(plot_cols)]:
            fig, ax = plt.subplots(figsize=(4,3))
            sns.boxplot(x=y_raw, y=X_raw[col], palette='viridis', ax=ax)
            ax.set_title(f"{col} by {target_col}")
            st.pyplot(fig)

# --- STEP 4: FEATURE ENGINEERING ---
st.header("4. Feature Engineering")
st.markdown("Categorical features have been one-hot encoded.")
st.write(f"Total features after encoding: **{X.shape[1]}**")

# --- STEP 5: MODEL BUILDING ---
st.header("5. Model Building & 6. Model Evaluation")

# Train Test Split & Scaling
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Model Selection
model_choice = st.selectbox(
    "Select Classification Algorithm",
    ["Logistic Regression", "Decision Tree", "Random Forest Classifier", "KNN"]
)

if model_choice == "Logistic Regression":
    model = LogisticRegression(random_state=42, max_iter=1000)
elif model_choice == "Decision Tree":
    model = DecisionTreeClassifier(random_state=42)
elif model_choice == "Random Forest Classifier":
    model = RandomForestClassifier(n_estimators=100, random_state=42)
else:
    model = KNeighborsClassifier(n_neighbors=5)

# Train the model
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)

# Evaluation
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average='weighted')
rec = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')
cm = confusion_matrix(y_test, y_pred)

st.subheader(f"Evaluation Metrics for {model_choice}")
col_m1, col_m2, col_m3, col_m4 = st.columns(4)
col_m1.metric("Accuracy", f"{acc:.4f}")
col_m2.metric("Precision", f"{prec:.4f}")
col_m3.metric("Recall", f"{rec:.4f}")
col_m4.metric("F1 Score", f"{f1:.4f}")

st.subheader("Confusion Matrix")
fig, ax = plt.subplots(figsize=(4,3))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False,
            xticklabels=le_target.classes_, yticklabels=le_target.classes_)
ax.set_xlabel('Predicted Label')
ax.set_ylabel('True Label')
st.pyplot(fig)
