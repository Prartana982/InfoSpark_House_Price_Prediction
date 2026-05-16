import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
import joblib
import os

# File paths
data_file = 'cleaned_BostonHousing.csv'
model_file = 'housing_model.pkl'

def visualize_results():
    # 1. Load data and model
    if not (os.path.exists(data_file) and os.path.exists(model_file)):
        print("Required files missing. Please run clean_boston.py and train_model.py.")
        return

    df = pd.read_csv(data_file)
    model = joblib.load(model_file)
    
    target = 'median_home_value'
    X = df.drop(columns=[target])
    y = df[target]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 2. Predict
    y_pred = model.predict(X_test)

    # 3. Create Multi-plot Visualization
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Plot 1: Actual vs Predicted
    sns.scatterplot(x=y_test, y=y_pred, ax=axes[0], alpha=0.6)
    axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    axes[0].set_xlabel('Actual Price')
    axes[0].set_ylabel('Predicted Price')
    axes[0].set_title('Actual vs Predicted Prices')

    # Plot 2: Residual Distribution
    residuals = y_test - y_pred
    sns.histplot(residuals, kde=True, ax=axes[1], color='purple')
    axes[1].axvline(0, color='red', linestyle='--')
    axes[1].set_xlabel('Residual (Actual - Predicted)')
    axes[1].set_title('Distribution of Residuals')

    plt.tight_layout()
    output_path = 'model_performance.png'
    plt.savefig(output_path)
    print(f"Visualization saved to {output_path}")

    # Plot 3: Feature Importance (if applicable)
    if hasattr(model, 'feature_importances_'):
        plt.figure(figsize=(10, 8))
        importances = pd.Series(model.feature_importances_, index=X.columns).sort_values()
        importances.plot(kind='barh', color='skyblue')
        plt.title('Feature Importances')
        plt.xlabel('Importance Score')
        plt.tight_layout()
        plt.savefig('feature_importance.png')
        print("Feature importance plot saved to feature_importance.png")

if __name__ == "__main__":
    visualize_results()
