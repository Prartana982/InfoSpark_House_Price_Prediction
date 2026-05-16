import pandas as pd
import os

# Define file paths
input_file = 'BostonHousing.csv'
output_file = 'cleaned_BostonHousing.csv'

def clean_data():
    # Check if file exists
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found.")
        return

    # 1. Load the dataset
    print(f"Loading {input_file}...")
    df = pd.read_csv(input_file)
    
    print(f"Initial shape: {df.shape}")
    print("\nInitial columns:")
    print(df.columns.tolist())

    # 2. Handle Duplicates
    initial_rows = len(df)
    df = df.drop_duplicates()
    dropped_rows = initial_rows - len(df)
    if dropped_rows > 0:
        print(f"\nDropped {dropped_rows} duplicate rows.")
    else:
        print("\nNo duplicate rows found.")

    # 3. Handle Missing Values
    # Check for missing values
    missing_values = df.isnull().sum()
    if missing_values.sum() > 0:
        print("\nMissing values found:")
        print(missing_values[missing_values > 0])
        
        # Strategy: Impute numeric columns with median
        numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
        for col in numeric_cols:
             df[col] = df[col].fillna(df[col].median())
        print("Imputed missing values with median.")
    else:
        print("\nNo missing values found.")

    # 4. Data Type Conversion
    # 'chas' is a dummy variable (1 if tract bounds river; 0 otherwise). 
    # It should be integer type.
    if 'chas' in df.columns:
        df['chas'] = df['chas'].astype(int)

    # 5. Rename columns for clarity (optional, but good practice)
    # The standard names are quite cryptic.
    column_mapping = {
        'crim': 'crime_rate',
        'zn': 'residential_zone_pct',
        'indus': 'industrial_zone_pct',
        'chas': 'near_river_binary',
        'nox': 'nitric_oxide_conc',
        'rm': 'avg_rooms',
        'age': 'percent_old_buildings',
        'dis': 'distance_to_employment',
        'rad': 'highway_access_index',
        'tax': 'property_tax_rate',
        'ptratio': 'pupil_teacher_ratio',
        'b': 'black_population_prop',
        'lstat': 'percent_lower_status',
        'medv': 'median_home_value'
    }
    df = df.rename(columns=column_mapping)
    print("\nRenamed columns to be more descriptive.")

    # 6. Feature Engineering
    print("\nPerforming Feature Engineering...")
    
    # 6.1 Create 'rooms_per_household' (avg_rooms is already avg rooms per dwelling)
    # 6.2 Log transformation for highly skewed features like crime_rate
    import numpy as np
    df['log_crime_rate'] = np.log1p(df['crime_rate'])
    
    # 6.3 Tax per pupil (combining tax and ptratio)
    df['tax_per_pupil'] = df['property_tax_rate'] / df['pupil_teacher_ratio']
    
    # 6.4 Binary feature for high crime areas
    crime_threshold = df['crime_rate'].quantile(0.75)
    df['high_crime_area'] = (df['crime_rate'] > crime_threshold).astype(int)

    print(f"Added new features: log_crime_rate, tax_per_pupil, high_crime_area")

    # 7. Save cleaned data
    df.to_csv(output_file, index=False)
    print(f"\nCleaned dataset saved to '{output_file}'.")
    print(f"Final shape: {df.shape}")
    print("\nFirst 5 rows of cleaned data:")
    pd.set_option('display.max_columns', None)
    print(df.head())

if __name__ == "__main__":
    clean_data()
