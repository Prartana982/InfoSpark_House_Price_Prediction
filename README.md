# House Price Prediction

This project analyzes Boston housing data to predict median home values using advanced regression algorithms and feature engineering.

## Key Features
- **Feature Engineering**: Includes log transformations, interaction terms, and categorical encoding.
- **Model Comparison**: Evaluates Multiple Linear Regression, Ridge Regression, and Random Forest.
- **Performance Metrics**: Tracks MSE, MAE, and R-squared.
- **Visualizations**: Generates performance plots and feature importance charts.

## Requirement Mapping

| Requirement | Implementation | Evidence |
| :--- | :--- | :--- |
| **Predict prices** | `app.py`, `train_model.py` | `predict()` function in `app.py` |
| **Regression algorithms** | `train_model.py` | LR, Ridge, and Random Forest implemented |
| **Feature engineering** | `clean_boston.py` | Created `log_crime_rate`, `tax_per_pupil`, `high_crime_area` |
| **Train and test model** | `train_model.py` | 80/20 split and evaluation prints (MSE, R2) |
| **Visualize predictions** | `visualize_predictions.py` | Generates `model_performance.png` and `feature_importance.png` |

## Setup & Run Pipeline

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Execute Pipeline**:
    ```bash
    python clean_boston.py        # Data cleaning & Engineering
    python train_model.py         # Advanced model training
    python visualize_predictions.py # Generate charts
    python app.py                 # Launch UI
    ```
    .venv\Scripts\activate
    # macOS/Linux:
    source .venv/bin/activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## Usage

1.  **Clean the data:**
    Run the cleaning script to process the raw CSV file.
    ```bash
    python clean_boston.py
    ```
    This will generate `cleaned_BostonHousing.csv`.

2.  **Train the model:**
    Train the Linear Regression model and view performance metrics (MSE, R2 Score).
    ```bash
    python train_model.py
    ```

3.  **Visualize predictions:**
    Generate a plot comparing actual vs. predicted home values.
    ```bash
    python visualize_predictions.py
    ```
    This will display the plot and/or save it as `prediction_visualization.png` (depending on script configuration).
