# %% [markdown]
# # Customer Churn Prediction System
# Build a machine learning model that predicts whether a customer will leave (churn) or continue using a service.

# %% [markdown]
# ## 1. Data Collection
# Importing libraries and generating a dummy telecom dataset.

# %%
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

np.random.seed(42)
n_samples = 1000

data = {
    'Customer_ID': [f'CUST_{i:04d}' for i in range(n_samples)],
    'Age': np.random.randint(18, 70, n_samples),
    'Gender': np.random.choice(['Male', 'Female'], n_samples),
    'Subscription_Plan': np.random.choice(['Basic', 'Premium', 'Pro'], n_samples),
    'Tenure_Months': np.random.randint(1, 72, n_samples),
    'Monthly_Charges': np.random.uniform(20.0, 120.0, n_samples),
}
data['Total_Charges'] = data['Tenure_Months'] * data['Monthly_Charges']

# Introduce missing values to simulate real world data
missing_indices = np.random.choice(n_samples, 20, replace=False)
data['Total_Charges'][missing_indices] = np.nan

# Target Variable
churn_prob = (data['Monthly_Charges'] / 120.0) * 0.4 + (1 - data['Tenure_Months']/72.0) * 0.5
data['Churn'] = [1 if np.random.rand() < p else 0 for p in churn_prob]

df = pd.DataFrame(data)
df.head()

# %% [markdown]
# ## 2. Data Preprocessing
# Handling missing values, encoding categorical variables, and train-test splitting.

# %%
# Handle missing values
df['Total_Charges'].fillna(df['Total_Charges'].median(), inplace=True)

# Encode categorical variables
le_gender = LabelEncoder()
df['Gender'] = le_gender.fit_transform(df['Gender'])

df = pd.get_dummies(df, columns=['Subscription_Plan'], drop_first=True)
df.head()

# %% [markdown]
# ## 3. Exploratory Data Analysis (EDA)
# Visualizing churn distribution and correlations.

# %%
plt.figure(figsize=(6,4))
sns.countplot(x='Churn', data=df)
plt.title('Churn Distribution')
plt.show()

# %%
plt.figure(figsize=(6,4))
sns.boxplot(x='Churn', y='Monthly_Charges', data=df)
plt.title('Monthly Charges vs Churn')
plt.show()

# %%
plt.figure(figsize=(10,8))
corr = df.drop('Customer_ID', axis=1).corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Heatmap')
plt.show()

# %% [markdown]
# ## 4. Feature Engineering
# Creating average monthly spend.

# %%
df['Avg_Spend_Per_Month'] = df['Total_Charges'] / (df['Tenure_Months'] + 1e-5)
df.drop('Customer_ID', axis=1, inplace=True)
df.head()

# %% [markdown]
# ## 5. Model Building & 6. Model Evaluation
# Splitting the data, scaling, training models, and evaluating them.

# %%
X = df.drop('Churn', axis=1)
y = df['Churn']

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Define models
models = {
    "Logistic Regression": LogisticRegression(random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5)
}

# Evaluate models
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    
    print(f"--- {name} ---")
    print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
    print(f"F1 Score:  {f1_score(y_test, y_pred):.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\n")
