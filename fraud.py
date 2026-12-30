Cell 1 – Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


Cell 2 – Load dataset
Download and extract the CSV from Kaggle, then upload it into your ByteXL Jupyter notebook.
data = pd.read_csv('bank_transaction_data.csv')

print(data.head())
print("Dataset shape:", data.shape)
print(data.columns)


Change the filename to the exact CSV filename you downloaded from Kaggle.
Cell 3 – Explore the dataset
print("Dataset information:")
data.info()

print("\nStatistical summary:")
print(data.describe())

print("\nMissing values:")
print(data.isnull().sum())

print("\nDuplicate records:", data.duplicated().sum())

print("\nFraud distribution:")
print(data['is_fraud'].value_counts())

sns.countplot(x='is_fraud', data=data)
plt.title("Fraud and Genuine Transactions")
plt.xlabel("0 = Genuine, 1 = Fraud")
plt.show()


Cell 4 – Data preprocessing
# Select required columns
data = data[['transaction_amount', 'transaction_freq_monthly',
             'account_age_years', 'is_international', 'is_fraud']]

# Convert international transaction into numbers
data['is_international'] = data['is_international'].replace({
    'Yes': 1, 'No': 0, 'yes': 1, 'no': 0, True: 1, False: 0
})

# Remove missing values
data = data.dropna()

X = data.drop('is_fraud', axis=1)
y = data['is_fraud'].astype(int)

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale the data
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

print("Data preprocessing completed")


Cell 5 – Apply Isolation Forest
model = IsolationForest(contamination='auto', random_state=42)

model.fit(X_train)

pred = model.predict(X_test)

# Convert -1 to fraud (1) and 1 to genuine (0)
pred = np.where(pred == -1, 1, 0)

print("Anomaly detection completed")
print("Detected fraud:", sum(pred))
print("Actual fraud:", sum(y_test))


Cell 6 – Compare and evaluate results
print("Accuracy:", accuracy_score(y_test, pred))
print("Precision:", precision_score(y_test, pred, zero_division=0))
print("Recall:", recall_score(y_test, pred, zero_division=0))
print("F1 Score:", f1_score(y_test, pred, zero_division=0))

result = pd.DataFrame({
    'Actual': y_test.values,
    'Predicted': pred
})

print("\nActual vs Predicted:")
print(result.head(10))


Cell 7 – Confusion matrix
cm = confusion_matrix(y_test, pred)

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')

plt.title("Fraud Detection Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


Cell 8 – Limitations and improvements
print("Limitations:")
print("1. Isolation Forest may detect genuine transactions as fraud.")
print("2. Fraud transactions are usually less than genuine transactions.")
print("3. The model may not detect all types of fraud.")

print("\nPossible Improvements:")
print("1. Use more transaction records.")
print("2. Try Random Forest and other anomaly detection algorithms.")
print("3. Use more customer and transaction details.")
print("4. Retrain the model with updated transaction data.")