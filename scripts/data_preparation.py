"""
Aadhaar Hackathon - Phase 1: Data Preparation
==============================================
This script loads, cleans, and merges all Aadhaar datasets.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Paths
DATA_DIR = Path(__file__).parent.parent / "data"
OUTPUT_DIR = Path(__file__).parent.parent / "data"

# State name standardization mapping
STATE_MAPPING = {
    # ===== West Bengal variations (ALL found) =====
    'west bengal': 'West Bengal',
    'West bengal': 'West Bengal',  # mixed case
    'west Bengal': 'West Bengal',  # mixed case
    'West  Bengal': 'West Bengal',  # double space
    'West Bangal': 'West Bengal',
    'West Bengli': 'West Bengal',
    'Westbengal': 'West Bengal',
    'WESTBENGAL': 'West Bengal',
    'WEST BENGAL': 'West Bengal',
    
    # ===== Tamil Nadu variations =====
    'tamilnadu': 'Tamil Nadu',
    'Tamilnadu': 'Tamil Nadu',
    'TAMIL NADU': 'Tamil Nadu',
    
    # ===== Lowercase variations =====
    'andhra pradesh': 'Andhra Pradesh',
    'odisha': 'Odisha',
    'uttar pradesh': 'Uttar Pradesh',
    'madhya pradesh': 'Madhya Pradesh',
    'karnataka': 'Karnataka',
    'maharashtra': 'Maharashtra',
    'rajasthan': 'Rajasthan',
    'gujarat': 'Gujarat',
    'bihar': 'Bihar',
    
    # ===== All caps =====
    'ODISHA': 'Odisha',
    
    # ===== Old/legacy names =====
    'Orissa': 'Odisha',
    'Uttaranchal': 'Uttarakhand',
    'Pondicherry': 'Puducherry',
    
    # ===== Jammu Kashmir variations =====
    'Jammu And Kashmir': 'Jammu and Kashmir',
    'Jammu & Kashmir': 'Jammu and Kashmir',
    'JAMMU AND KASHMIR': 'Jammu and Kashmir',
    
    # ===== Andaman variations =====
    'Andaman & Nicobar Islands': 'Andaman and Nicobar Islands',
    
    # ===== DNH and Daman Diu (all variants) =====
    'Dadra & Nagar Haveli': 'DNH and Daman Diu',
    'Daman & Diu': 'DNH and Daman Diu',
    'Dadra and Nagar Haveli and Daman and Diu': 'DNH and Daman Diu',
    'Dadra and Nagar Haveli': 'DNH and Daman Diu',
    'Daman and Diu': 'DNH and Daman Diu',
    'The Dadra And Nagar Haveli And Daman And Diu': 'DNH and Daman Diu',
    
    # ===== Spelling variations =====
    'Chhatisgarh': 'Chhattisgarh',
}

# Invalid state names to filter out (includes numeric codes and city names mistakenly used as states)
INVALID_STATES = {
    # Numeric/header values
    '10000', '100000', '0', '', 'state', 'State', 'STATE', 'NA', 'N/A', 'null', 'None',
    # City names that appeared as states (data quality issue)
    'BALANAGAR', 'Balanagar',
    'Darbhanga',
    'Jaipur',
    'Madanapalle',
    'Nagpur',
    'Puttenahalli',
    'Raja Annamalai Puram',
}



def load_csv_files(folder_name: str) -> pd.DataFrame:
    """Load and concatenate all CSV files from a folder."""
    folder_path = DATA_DIR / folder_name
    csv_files = list(folder_path.glob("*.csv"))
    
    print(f"Loading {len(csv_files)} files from {folder_name}...")
    
    dfs = []
    for f in csv_files:
        df = pd.read_csv(f)
        dfs.append(df)
        print(f"  - {f.name}: {len(df):,} rows")
    
    combined = pd.concat(dfs, ignore_index=True)
    print(f"  Total: {len(combined):,} rows\n")
    return combined


def standardize_state_names(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize state names using mapping."""
    df['state_original'] = df['state']
    df['state'] = df['state'].replace(STATE_MAPPING)
    
    # Report changes
    changed = df[df['state'] != df['state_original']]
    if len(changed) > 0:
        print(f"  Standardized {len(changed):,} state name variations")
    
    return df


def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Parse date column and add temporal features."""
    df['date'] = pd.to_datetime(df['date'], format='%d-%m-%Y', errors='coerce')
    
    # Add temporal features
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['month_name'] = df['date'].dt.month_name()
    df['day'] = df['date'].dt.day
    df['weekday'] = df['date'].dt.dayofweek
    df['weekday_name'] = df['date'].dt.day_name()
    df['week_of_year'] = df['date'].dt.isocalendar().week
    df['is_weekend'] = df['weekday'].isin([5, 6])
    
    return df


def clean_dataset(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    """Apply all cleaning steps to a dataset."""
    print(f"Cleaning {dataset_name}...")
    
    # Remove header rows that got mixed in
    df = df[df['state'] != 'state'].copy()
    
    # Standardize states
    df = standardize_state_names(df)
    
    # Filter out invalid state names
    invalid_count = df['state'].isin(INVALID_STATES).sum()
    if invalid_count > 0:
        print(f"  Removed {invalid_count:,} rows with invalid state names")
        df = df[~df['state'].isin(INVALID_STATES)]
    
    # Parse dates
    df = parse_dates(df)
    
    # Convert numeric columns
    numeric_cols = [c for c in df.columns if c not in ['date', 'state', 'state_original', 'district', 'pincode', 
                                                         'year', 'month', 'month_name', 'day', 'weekday', 
                                                         'weekday_name', 'week_of_year', 'is_weekend']]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)
    
    # Ensure pincode is string (preserve leading zeros if any)
    df['pincode'] = df['pincode'].astype(str)
    
    # Add dataset source
    df['source'] = dataset_name
    
    # Report null dates
    null_dates = df['date'].isna().sum()
    if null_dates > 0:
        print(f"  Warning: {null_dates} rows with invalid dates")
        df = df.dropna(subset=['date'])
    
    print(f"  Final rows: {len(df):,}\n")
    return df


def generate_summary_stats(df: pd.DataFrame, name: str):
    """Print summary statistics for a dataset."""
    print(f"\n{'='*60}")
    print(f"Summary: {name}")
    print(f"{'='*60}")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"Unique states: {df['state'].nunique()}")
    print(f"Unique districts: {df['district'].nunique()}")
    print(f"Unique pincodes: {df['pincode'].nunique()}")
    print(f"Total rows: {len(df):,}")
    
    # Numeric columns summary
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    numeric_cols = [c for c in numeric_cols if c not in ['year', 'month', 'day', 'weekday', 'week_of_year']]
    if len(numeric_cols) > 0:
        print(f"\nNumeric columns totals:")
        for col in numeric_cols:
            print(f"  {col}: {df[col].sum():,}")


def main():
    print("="*60)
    print("AADHAAR DATA PREPARATION - PHASE 1")
    print("="*60 + "\n")
    
    # Load all datasets
    biometric_df = load_csv_files("api_data_aadhar_biometric")
    demographic_df = load_csv_files("api_data_aadhar_demographic")
    enrolment_df = load_csv_files("api_data_aadhar_enrolment")
    
    # Clean each dataset
    biometric_clean = clean_dataset(biometric_df, "biometric")
    demographic_clean = clean_dataset(demographic_df, "demographic")
    enrolment_clean = clean_dataset(enrolment_df, "enrolment")
    
    # Generate summaries
    generate_summary_stats(biometric_clean, "Biometric Updates")
    generate_summary_stats(demographic_clean, "Demographic Updates")
    generate_summary_stats(enrolment_clean, "Enrolment")
    
    # Save cleaned datasets
    print("\n" + "="*60)
    print("Saving cleaned datasets...")
    print("="*60)
    
    biometric_clean.to_csv(OUTPUT_DIR / "biometric_clean.csv", index=False)
    print(f"Saved: biometric_clean.csv")
    
    demographic_clean.to_csv(OUTPUT_DIR / "demographic_clean.csv", index=False)
    print(f"Saved: demographic_clean.csv")
    
    enrolment_clean.to_csv(OUTPUT_DIR / "enrolment_clean.csv", index=False)
    print(f"Saved: enrolment_clean.csv")
    
    # Create a combined dataset for cross-analysis
    # Aggregate to state-district-date level
    print("\nCreating combined state-district-date summary...")
    
    bio_agg = biometric_clean.groupby(['date', 'state', 'district']).agg({
        'bio_age_5_17': 'sum',
        'bio_age_17_': 'sum'
    }).reset_index()
    bio_agg['bio_total'] = bio_agg['bio_age_5_17'] + bio_agg['bio_age_17_']
    
    demo_agg = demographic_clean.groupby(['date', 'state', 'district']).agg({
        'demo_age_5_17': 'sum',
        'demo_age_17_': 'sum'
    }).reset_index()
    demo_agg['demo_total'] = demo_agg['demo_age_5_17'] + demo_agg['demo_age_17_']
    
    enrol_agg = enrolment_clean.groupby(['date', 'state', 'district']).agg({
        'age_0_5': 'sum',
        'age_5_17': 'sum',
        'age_18_greater': 'sum'
    }).reset_index()
    enrol_agg['enrol_total'] = enrol_agg['age_0_5'] + enrol_agg['age_5_17'] + enrol_agg['age_18_greater']
    
    # Merge all
    combined = bio_agg.merge(demo_agg, on=['date', 'state', 'district'], how='outer')
    combined = combined.merge(enrol_agg, on=['date', 'state', 'district'], how='outer')
    combined = combined.fillna(0)
    
    # Add temporal features
    combined['month'] = combined['date'].dt.month
    combined['month_name'] = combined['date'].dt.month_name()
    combined['weekday_name'] = combined['date'].dt.day_name()
    combined['is_weekend'] = combined['date'].dt.dayofweek.isin([5, 6])
    
    combined.to_csv(OUTPUT_DIR / "combined_district_daily.csv", index=False)
    print(f"Saved: combined_district_daily.csv ({len(combined):,} rows)")
    
    # State-level monthly summary
    state_monthly = combined.groupby(['state', 'month', 'month_name']).agg({
        'bio_total': 'sum',
        'demo_total': 'sum', 
        'enrol_total': 'sum',
        'bio_age_5_17': 'sum',
        'bio_age_17_': 'sum',
        'demo_age_5_17': 'sum',
        'demo_age_17_': 'sum',
        'age_0_5': 'sum',
        'age_5_17': 'sum',
        'age_18_greater': 'sum'
    }).reset_index()
    state_monthly['total_activity'] = state_monthly['bio_total'] + state_monthly['demo_total'] + state_monthly['enrol_total']
    
    state_monthly.to_csv(OUTPUT_DIR / "state_monthly_summary.csv", index=False)
    print(f"Saved: state_monthly_summary.csv ({len(state_monthly):,} rows)")
    
    # Overall state summary
    state_summary = combined.groupby('state').agg({
        'bio_total': 'sum',
        'demo_total': 'sum',
        'enrol_total': 'sum',
        'bio_age_5_17': 'sum',
        'bio_age_17_': 'sum',
        'demo_age_5_17': 'sum',
        'demo_age_17_': 'sum',
        'age_0_5': 'sum',
        'age_5_17': 'sum',
        'age_18_greater': 'sum',
        'district': 'nunique'
    }).reset_index()
    state_summary = state_summary.rename(columns={'district': 'num_districts'})
    state_summary['total_activity'] = state_summary['bio_total'] + state_summary['demo_total'] + state_summary['enrol_total']
    state_summary = state_summary.sort_values('total_activity', ascending=False)
    
    state_summary.to_csv(OUTPUT_DIR / "state_summary.csv", index=False)
    print(f"Saved: state_summary.csv ({len(state_summary):,} rows)")
    
    print("\n" + "="*60)
    print("DATA PREPARATION COMPLETE!")
    print("="*60)
    print("\nOutput files:")
    print("  - biometric_clean.csv (cleaned biometric updates)")
    print("  - demographic_clean.csv (cleaned demographic updates)")
    print("  - enrolment_clean.csv (cleaned enrolment data)")
    print("  - combined_district_daily.csv (merged at district-date level)")
    print("  - state_monthly_summary.csv (state-level monthly aggregates)")
    print("  - state_summary.csv (overall state totals)")


if __name__ == "__main__":
    main()
