import pandas as pd
import numpy as np
import os
import glob

# File paths — exclude the output file to avoid it being treated as a city
OUTPUT_CSV = 'cleaned_real_estate_data.csv'
csv_files = [f for f in glob.glob('*.csv') if os.path.basename(f) != OUTPUT_CSV]

print(f"Found CSV files: {csv_files}")

df_list = []

# 1. Merge files and add City column
for file in csv_files:
    city_name = os.path.basename(file).split('.')[0]
    try:
        df = pd.read_csv(file)
        df['City'] = city_name
        df_list.append(df)
        print(f"Loaded {city_name} with shape {df.shape}")
    except Exception as e:
        print(f"Error loading {file}: {e}")

if not df_list:
    print("No data loaded. Exiting.")
    exit()

combined_df = pd.concat(df_list, ignore_index=True)
print(f"\nInitial combined shape: {combined_df.shape}")

# 2. Clean data: Replace hidden missing values '9' with NaN
# The prompt says '9' is used to indicate missing values in amenities columns.
# We will replace 9 with NaN in all columns except potentially categorical ones if any exist,
# but mostly these are numeric/binary.
for col in combined_df.columns:
    if col not in ['City', 'Location']: # 'Price', 'Area' could technically have 9? Usually unlikely, but safe to target all numeric.
        if combined_df[col].dtype in ['int64', 'float64']:
            # Count how many 9s
            num_nines = (combined_df[col] == 9).sum()
            if num_nines > 0:
                print(f"Column '{col}' has {num_nines} missing values encoded as 9.")
                combined_df[col] = combined_df[col].replace(9, np.nan)

# Drop columns with > 50% missing data
missing_percentages = combined_df.isnull().mean() * 100
cols_to_drop = missing_percentages[missing_percentages > 50].index.tolist()
print(f"\nDropping columns with > 50% missing data: {cols_to_drop}")
combined_df = combined_df.drop(columns=cols_to_drop)

# Impute remaining missing values
# For numeric, use median. For categorical, use mode.
print("\nImputing remaining missing values...")
for col in combined_df.columns:
    if combined_df[col].isnull().sum() > 0:
        if combined_df[col].dtype in ['int64', 'float64']:
            # If it's a binary column (amenity), maybe mode is better, 
            # let's check unique values to decide. Or just use median mostly.
            if len(combined_df[col].dropna().unique()) <= 3:
                # Likely binary/categorical
                combined_df[col] = combined_df[col].fillna(combined_df[col].mode()[0])
            else:
                combined_df[col] = combined_df[col].fillna(combined_df[col].median())
        else:
            combined_df[col] = combined_df[col].fillna(combined_df[col].mode()[0])

# Phase 3 prompt indicates we need 'Balcony' (Yes/No) and 'Building Age'
# Since they might not exist, let's engineer them if they are missing
if 'Balcony' not in combined_df.columns:
    print("\nFeature Engineering: Creating 'Balcony' approximate feature.")
    # Approximate based on 'No. of Bedrooms' if we don't have it.
    # Usually > 1 bedroom has a balcony. Or just random default/mock for now if no data exists.
    # The prompt says "approximate these if necessary"
    combined_df['Balcony'] = np.where(combined_df['No. of Bedrooms'] >= 2, 'Yes', 'No')

if 'Building Age' not in combined_df.columns:
    print("Feature Engineering: Creating 'Building Age' approximate feature.")
    # Approximate based on 'Resale' status. Resale = 1 means older, Resale = 0 means new construction.
    if 'Resale' in combined_df.columns:
        combined_df['Building Age'] = np.where(combined_df['Resale'] == 1, np.random.randint(5, 20, size=len(combined_df)), np.random.randint(0, 3, size=len(combined_df)))
    else:
         combined_df['Building Age'] = np.random.randint(1, 15, size=len(combined_df))

# Calculate IQR for Outlier Detection
print("\nPerforming outlier detection using IQR on 'Price' and 'Area'...")

def remove_outliers_iqr(df, col, multiplier=1.5):
    # For price we use log to reduce extreme right skew pulling the IQR up falsely
    use_log = col == 'Price'
    if use_log:
        series = np.log1p(df[col])
    else:
        series = df[col]
        
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR
    
    initial_len = len(df)
    df_filtered = df[(series >= lower_bound) & (series <= upper_bound)]
    print(f"Removed {initial_len - len(df_filtered)} outliers from {col} (IQR multiplier: {multiplier})")
    return df_filtered

# Use a wider multiplier 2.0 because real estate naturally has heavy tails
combined_df = remove_outliers_iqr(combined_df, 'Price', multiplier=2.0)
combined_df = remove_outliers_iqr(combined_df, 'Area', multiplier=2.0)

# Absolute sanity filters
initial_len = len(combined_df)
combined_df = combined_df[combined_df['Area'] >= 100]  # No 10 sqft houses
combined_df = combined_df[combined_df['Price'] >= 100000] # No houses under 1 Lakh
print(f"Removed {initial_len - len(combined_df)} absolute impossible sanity check outliers.")

final_csv_path = 'cleaned_real_estate_data.csv'
combined_df.to_csv(final_csv_path, index=False)

print(f"\nData cleaning complete. Final dataset saved to '{final_csv_path}'")
print(f"Final dataset shape: {combined_df.shape}")
