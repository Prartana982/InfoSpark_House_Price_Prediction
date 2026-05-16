import gradio as gr
import pandas as pd
import joblib
import numpy as np
import os

# File paths
model_path = 'housing_model.pkl'
data_path = 'cleaned_BostonHousing.csv'

def predict_price(avg_rooms, percent_lower_status, crime_rate, distance_to_employment, pupil_teacher_ratio):
    if not os.path.exists(model_path):
        return "Error: Model file not found. Please run train_model.py first."
    
    # Load model
    model = joblib.load(model_path)
    
    # We need to provide ALL features the model was trained on.
    # To keep the UI simple, we'll use median values for the others.
    df_full = pd.read_csv(data_path)
    medians = df_full.median()
    
    # Prepare input vector (matching the column order of the training data)
    # The columns are: 
    # crime_rate, residential_zone_pct, industrial_zone_pct, near_river_binary, 
    # nitric_oxide_conc, avg_rooms, percent_old_buildings, distance_to_employment, 
    # highway_access_index, property_tax_rate, pupil_teacher_ratio, 
    # black_population_prop, percent_lower_status, log_crime_rate, tax_per_pupil, high_crime_area
    
    input_data = medians.drop('median_home_value').to_dict()
    
    # Update with user inputs
    input_data['crime_rate'] = crime_rate
    input_data['avg_rooms'] = avg_rooms
    input_data['distance_to_employment'] = distance_to_employment
    input_data['pupil_teacher_ratio'] = pupil_teacher_ratio
    input_data['percent_lower_status'] = percent_lower_status
    
    # Recalculate engineered features
    input_data['log_crime_rate'] = np.log1p(crime_rate)
    input_data['tax_per_pupil'] = input_data['property_tax_rate'] / pupil_teacher_ratio
    # high_crime_area calculation - using same logic as clean_boston.py (quantile 0.75)
    crime_threshold = df_full['crime_rate'].quantile(0.75)
    input_data['high_crime_area'] = 1 if crime_rate > crime_threshold else 0
    
    # Convert to DataFrame (ensure correct column order)
    feature_order = [
        'crime_rate', 'residential_zone_pct', 'industrial_zone_pct', 'near_river_binary',
        'nitric_oxide_conc', 'avg_rooms', 'percent_old_buildings', 'distance_to_employment',
        'highway_access_index', 'property_tax_rate', 'pupil_teacher_ratio',
        'black_population_prop', 'percent_lower_status', 'log_crime_rate', 'tax_per_pupil',
        'high_crime_area'
    ]
    
    input_df = pd.DataFrame([input_data])[feature_order]
    
    # Prediction
    prediction = model.predict(input_df)[0]
    
    # Generate visualization for the interface
    import matplotlib.pyplot as plt
    import seaborn as sns
    import io
    from PIL import Image

    # 1. Actual vs Predicted Plot
    plt.figure(figsize=(10, 6))
    
    # Load actual data for context
    y_actual = df_full['median_home_value']
    y_all_pred = model.predict(df_full.drop(columns=['median_home_value'])[feature_order])
    
    sns.scatterplot(x=y_actual, y=y_all_pred, alpha=0.4, label='Training Data')
    plt.scatter([df_full['median_home_value'].mean()], [prediction], color='red', s=200, marker='*', label='Your Prediction', zorder=5)
    
    # Reference line
    min_val = min(y_actual.min(), prediction)
    max_val = max(y_actual.max(), prediction)
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
    
    plt.xlabel('Actual Price')
    plt.ylabel('Predicted Price')
    plt.title('Actual vs Predicted Prices (Red Star = Your Input)')
    plt.legend()
    
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    feat_img = Image.open(buf)
    
    # Get model performance metrics (re-calculating on full dataset for overview)
    try:
        y_all_pred = model.predict(df_full.drop(columns=['median_home_value'])[feature_order])
        from sklearn.metrics import mean_squared_error, r2_score
        mse = mean_squared_error(df_full['median_home_value'], y_all_pred)
        r2 = r2_score(df_full['median_home_value'], y_all_pred)
        
        # Comprehensive performance metrics with specific units
        accuracy_pct = r2 * 100
        metrics_info = f"""
### 📈 System Performance Metrics
*   **Prediction Accuracy (R²):** **{accuracy_pct:.1f}%**
    *   *Measures how well the system matches real market prices.*
*   **System Loss (MSE):** **{mse:.2f} (Value²)**
    *   *The average squared difference between estimates and actual values (in $1,000s squared).*
*   **Average Deviation:** **± {np.sqrt(mse):.2f} ($1,000s)**
    *   *Typically accurate to within **${np.sqrt(mse)*1000:,.0f}** of the true market value.*
        """
    except Exception as e:
        metrics_info = f"Metrics calculation unavailable. Error: {str(e)}"
    
    return f"${prediction*1000:,.2f}", feat_img, metrics_info

# Create UI
with gr.Blocks(title="House Price Estimator") as demo:
    gr.Markdown("# House Price Estimator")
    gr.Markdown("""
    Use the controls below to input property details. The system generates an estimated market value based on current neighborhood data Trends.
    """)
    
    with gr.Row():
        with gr.Column():
            gr.Markdown("### Property Details")
            avg_rooms = gr.Slider(3, 9, step=1, value=6, label="Number of Bedrooms/Rooms", info="Select the total count of rooms in the house.")
            lstat = gr.Slider(1, 40, value=12, label="Neighborhood Wealth (%)", info="1% = Luxury Area, 40% = Highly Industrial Area")
            crime = gr.Slider(0, 90, value=0.1, label="Safety (Crime Rate)", info="Lower is safer. Most neighborhoods are below 10.")
            dist = gr.Slider(1, 13, value=4, label="Distance to City Center (miles)", info="Distance to main business and employment hubs.")
            ptratio = gr.Slider(12, 22, value=18, label="School Crowding", info="12 = Small classes (Elite), 22 = Large classes (Standard)")
            submit_btn = gr.Button("Calculate Value", variant="primary")
            
        with gr.Column():
            gr.Markdown("### Valuation")
            output_text = gr.Text(label="Estimated Market Value")
            output_plot = gr.Image(label="Market Position (Red Star = Selected Profile)")
            output_metrics = gr.Markdown()

    submit_btn.click(
        fn=predict_price,
        inputs=[avg_rooms, lstat, crime, dist, ptratio],
        outputs=[output_text, output_plot, output_metrics]
    )

if __name__ == "__main__":
    demo.launch()
