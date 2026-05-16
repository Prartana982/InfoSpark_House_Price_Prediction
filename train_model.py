import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import os
import joblib

# File path
input_file = 'cleaned_BostonHousing.csv'
model_output = 'housing_model.pkl'

def train_and_evaluate():
    # 1. Load the clean dataset
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found. Please run clean_boston.py first.")
        return

    print(f"Loading {input_file}...")
    df = pd.read_csv(input_file)

    # 2. Assign target and features
    target_column = 'median_home_value'
    
    if target_column not in df.columns:
        print(f"Error: Target column '{target_column}' not found.")
        return

    X = df.drop(columns=[target_column])
    y = df[target_column]

    print(f"Features selected: {X.columns.tolist()}")

    # 3. Split the dataset
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 4. Compare Models
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42)
    }

    best_r2 = -float('inf')
    best_model_name = ""
    best_model = None

    print("\nTraining and comparing models...")
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"\nModel: {name}")
        print(f"  MSE: {mse:.2f}")
        print(f"  MAE: {mae:.2f}")
        print(f"  R2: {r2:.4f}")

        if r2 > best_r2:
            best_r2 = r2
            best_model_name = name
            best_model = model

    print(f"\nBest Model: {best_model_name} with R2: {best_r2:.4f}")

    # 5. Save the best model
    joblib.dump(best_model, model_output)
    print(f"Best model saved to '{model_output}'.")

    # 6. Feature Importance (for Random Forest)
    if best_model_name == "Random Forest":
        importances = pd.DataFrame({
            'Feature': X.columns,
            'Importance': best_model.feature_importances_
        }).sort_values(by='Importance', ascending=False)
        print("\nTop 5 Important Features (Random Forest):")
        print(importances.head(5))

if __name__ == "__main__":
    train_and_evaluate()
