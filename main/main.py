import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error

df = pd.read_excel('data_final.xlsx')
drop_cols = [
    "house no.",
    "coordinates(DMS)",
    "object",
    "Latitude(DD)",
    "Longitude (DD)",
    "Energy Output (kWh/day)",   
    "Monthly Savings (₹)",      
    "CO₂ Savings (Tonnes/Year)"
]
df = df.drop(columns=drop_cols, errors='ignore')

target_columns = ['Energy Output (kWh/year)', 'Annual Cost Savings (₹)']
X = df.drop(columns=target_columns)
y = df[target_columns]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.5, random_state=42
)

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('regressor', LinearRegression())
])

pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)

r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(r2)
print(rmse)

y_pred_df = pd.DataFrame(y_pred, columns=y_test.columns)
y_test_reset = y_test.reset_index(drop=True)
X_test_reset = X_test.reset_index(drop=True)
results = pd.concat([X_test_reset, y_pred_df], axis=1)

coefficients = pipeline.named_steps['regressor'].coef_
coef_df = pd.DataFrame(coefficients, columns=X.columns, index=target_columns)
print(coef_df)

top_energy = results.nlargest(5, 'Energy Output (kWh/year)')
top_cost = results.nlargest(5, 'Annual Cost Savings (₹)')

sns.set_theme(style='whitegrid')

plt.figure(figsize=(8, 5))
sns.barplot(
    x=top_energy.index.astype(str),
    y=top_energy['Energy Output (kWh/year)'],
    hue=top_energy.index.astype(str),
    palette='Greens',
    legend=False
)
plt.title('Top 5 Predicted Energy Output (kWh/year)')
plt.xlabel('Sample Index')
plt.ylabel('Energy Output (kWh/year)')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
sns.barplot(
    x=top_cost.index.astype(str),
    y=top_cost['Annual Cost Savings (₹)'],
    hue=top_cost.index.astype(str),
    palette='Blues',
    legend=False
)
plt.title('Top 5 Predicted Annual Cost Savings (₹)')
plt.xlabel('Sample Index')
plt.ylabel('Annual Cost Savings (₹)')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

plt.figure(figsize=(7, 6))
plt.scatter(y_test_reset['Energy Output (kWh/year)'], y_pred_df['Energy Output (kWh/year)'], alpha=0.7, color='green')
plt.plot([y_test_reset['Energy Output (kWh/year)'].min(), y_test_reset['Energy Output (kWh/year)'].max()],
         [y_test_reset['Energy Output (kWh/year)'].min(), y_test_reset['Energy Output (kWh/year)'].max()], 'k--')
plt.title('True vs Predicted Energy Output')
plt.xlabel('True Energy Output (kWh/year)')
plt.ylabel('Predicted Energy Output (kWh/year)')
plt.tight_layout()
plt.show()

plt.figure(figsize=(7, 6))
plt.scatter(y_test_reset['Annual Cost Savings (₹)'], y_pred_df['Annual Cost Savings (₹)'], alpha=0.7, color='blue')
plt.plot([y_test_reset['Annual Cost Savings (₹)'].min(), y_test_reset['Annual Cost Savings (₹)'].max()],
         [y_test_reset['Annual Cost Savings (₹)'].min(), y_test_reset['Annual Cost Savings (₹)'].max()], 'k--')
plt.title('True vs Predicted Cost Savings')
plt.xlabel('True Cost Savings (₹)')
plt.ylabel('Predicted Cost Savings (₹)')
plt.tight_layout()
plt.show()

residuals_energy = y_test_reset['Energy Output (kWh/year)'] - y_pred_df['Energy Output (kWh/year)']
plt.figure(figsize=(8, 6))
plt.scatter(y_pred_df['Energy Output (kWh/year)'], residuals_energy, alpha=0.7, color='green')
plt.axhline(0, color='black', linestyle='--')
plt.title('Residuals vs Predicted Energy Output')
plt.xlabel('Predicted Energy Output (kWh/year)')
plt.ylabel('Residuals (True - Predicted)')
plt.tight_layout()
plt.show()
