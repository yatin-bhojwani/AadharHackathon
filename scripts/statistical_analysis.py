"""
Aadhaar Hackathon - Phase 3: Statistical Analysis & Service Gap Index
=====================================================================
This script creates the Service Gap Index to identify underserved regions.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy import stats
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10

# Paths
DATA_DIR = Path(__file__).parent.parent / "data"
OUTPUT_DIR = Path(__file__).parent.parent / "plots"
OUTPUT_DIR.mkdir(exist_ok=True)

# India 2011 Census Population (approximate, for per-capita calculations)
# Source: Census of India 2011 (projected to 2025 estimates)
STATE_POPULATION = {
    'Uttar Pradesh': 240000000,
    'Maharashtra': 130000000,
    'Bihar': 130000000,
    'West Bengal': 100000000,
    'Madhya Pradesh': 90000000,
    'Tamil Nadu': 80000000,
    'Rajasthan': 85000000,
    'Karnataka': 70000000,
    'Gujarat': 70000000,
    'Andhra Pradesh': 55000000,
    'Odisha': 48000000,
    'Telangana': 40000000,
    'Kerala': 36000000,
    'Jharkhand': 40000000,
    'Assam': 36000000,
    'Punjab': 32000000,
    'Chhattisgarh': 32000000,
    'Haryana': 30000000,
    'Delhi': 20000000,
    'Jammu and Kashmir': 14000000,
    'Uttarakhand': 12000000,
    'Himachal Pradesh': 8000000,
    'Tripura': 4000000,
    'Meghalaya': 4000000,
    'Manipur': 3500000,
    'Nagaland': 2500000,
    'Goa': 1700000,
    'Arunachal Pradesh': 1800000,
    'Puducherry': 1600000,
    'Mizoram': 1300000,
    'Chandigarh': 1200000,
    'Sikkim': 700000,
    'Andaman and Nicobar Islands': 450000,
    'DNH and Daman Diu': 600000,
    'Ladakh': 300000,
    'Lakshadweep': 70000,
}


def load_data():
    """Load cleaned datasets."""
    print("Loading data...")
    state_summary = pd.read_csv(DATA_DIR / "state_summary.csv")
    combined = pd.read_csv(DATA_DIR / "combined_district_daily.csv", parse_dates=['date'])
    return state_summary, combined


def calculate_state_metrics(state_summary):
    """Calculate per-capita and normalized metrics for states."""
    print("\nCalculating state-level metrics...")
    
    # Add population data
    state_summary['population'] = state_summary['state'].map(STATE_POPULATION)
    
    # Filter only states with population data
    has_pop = state_summary[state_summary['population'].notna()].copy()
    
    # Per-capita calculations (per 1000 population)
    has_pop['enrol_per_1000'] = has_pop['enrol_total'] / has_pop['population'] * 1000
    has_pop['bio_per_1000'] = has_pop['bio_total'] / has_pop['population'] * 1000
    has_pop['demo_per_1000'] = has_pop['demo_total'] / has_pop['population'] * 1000
    has_pop['total_per_1000'] = has_pop['total_activity'] / has_pop['population'] * 1000
    
    # Z-scores for each metric
    has_pop['enrol_zscore'] = stats.zscore(has_pop['enrol_per_1000'])
    has_pop['bio_zscore'] = stats.zscore(has_pop['bio_per_1000'])
    has_pop['demo_zscore'] = stats.zscore(has_pop['demo_per_1000'])
    has_pop['total_zscore'] = stats.zscore(has_pop['total_per_1000'])
    
    # Activity per district (infrastructure density)
    has_pop['activity_per_district'] = has_pop['total_activity'] / has_pop['num_districts']
    has_pop['district_density_zscore'] = stats.zscore(has_pop['activity_per_district'])
    
    return has_pop


def calculate_service_gap_index(state_data):
    """
    Calculate a composite Service Gap Index.
    
    Components:
    1. Per-capita activity (Z-score, inverted - lower is worse)
    2. Child enrolment ratio (lower suggests delayed adoption)
    3. Activity consistency (more variability = worse infrastructure)
    
    Scale: 0-100 where 100 = best served, 0 = most underserved
    """
    print("\nCalculating Service Gap Index...")
    
    # Normalize total_zscore to 0-1 scale (invert so lower is worse)
    min_z, max_z = state_data['total_zscore'].min(), state_data['total_zscore'].max()
    state_data['activity_score'] = (state_data['total_zscore'] - min_z) / (max_z - min_z) * 100
    
    # Child enrolment ratio (0-5 as % of total enrolments)
    state_data['child_ratio'] = (state_data['age_0_5'] / state_data['enrol_total'].replace(0, np.nan) * 100).fillna(0)
    # Normalize to 0-100
    state_data['child_score'] = (state_data['child_ratio'] / state_data['child_ratio'].max()) * 100
    
    # District density score (normalized)
    min_d, max_d = state_data['activity_per_district'].min(), state_data['activity_per_district'].max()
    state_data['density_score'] = (state_data['activity_per_district'] - min_d) / (max_d - min_d) * 100
    
    # Composite Service Gap Index (weighted average)
    # 50% activity score, 25% child coverage, 25% district density
    state_data['service_gap_index'] = (
        state_data['activity_score'] * 0.50 +
        state_data['child_score'] * 0.25 +
        state_data['density_score'] * 0.25
    )
    
    return state_data


def calculate_district_metrics(combined):
    """Calculate district-level metrics and identify outliers."""
    print("\nCalculating district-level metrics...")
    
    # Aggregate by district
    district_data = combined.groupby(['state', 'district']).agg({
        'enrol_total': 'sum',
        'bio_total': 'sum',
        'demo_total': 'sum',
        'date': 'nunique'  # Number of active days
    }).reset_index()
    district_data.columns = ['state', 'district', 'enrol_total', 'bio_total', 'demo_total', 'active_days']
    
    district_data['total_activity'] = district_data['enrol_total'] + district_data['bio_total'] + district_data['demo_total']
    
    # Z-scores within each state (relative to state average)
    def state_zscore(group):
        if len(group) < 3:
            group['zscore'] = 0
        else:
            group['zscore'] = stats.zscore(group['total_activity'])
        return group
    
    district_data = district_data.groupby('state', group_keys=False).apply(state_zscore)
    
    # Global Z-score
    district_data['global_zscore'] = stats.zscore(district_data['total_activity'])
    
    # Identify significantly underperforming districts (Z < -1.5)
    district_data['underperforming'] = district_data['zscore'] < -1.5
    
    return district_data


def plot_service_gap_ranking(state_data):
    """Plot Service Gap Index ranking."""
    fig, ax = plt.subplots(figsize=(14, 10))
    
    sorted_data = state_data.sort_values('service_gap_index', ascending=True)
    
    # Color by gap severity
    colors = plt.cm.RdYlGn(sorted_data['service_gap_index'] / 100)
    
    bars = ax.barh(sorted_data['state'], sorted_data['service_gap_index'], color=colors)
    
    ax.set_xlabel('Service Gap Index (0 = Most Underserved, 100 = Best Served)')
    ax.set_title('Aadhaar Service Gap Index by State\n(Identifies regions needing infrastructure improvements)')
    ax.set_xlim(0, 100)
    
    # Add value labels
    for bar, val in zip(bars, sorted_data['service_gap_index']):
        ax.text(val + 1, bar.get_y() + bar.get_height()/2, f'{val:.1f}', va='center', fontsize=8)
    
    # Add threshold line
    ax.axvline(x=50, color='red', linestyle='--', alpha=0.7, label='Median threshold')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '09_service_gap_index.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: 09_service_gap_index.png")


def plot_per_capita_comparison(state_data):
    """Plot per-capita activity comparison."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 8))
    
    # Sort by total per 1000
    sorted_data = state_data.nlargest(20, 'total_per_1000')
    
    # Total activity per 1000
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(sorted_data)))
    axes[0].barh(sorted_data['state'], sorted_data['enrol_per_1000'], color='#2ecc71')
    axes[0].set_title('Enrolments per 1000 Population')
    axes[0].invert_yaxis()
    
    axes[1].barh(sorted_data['state'], sorted_data['bio_per_1000'], color='#3498db')
    axes[1].set_title('Biometric Updates per 1000 Population')
    axes[1].invert_yaxis()
    
    axes[2].barh(sorted_data['state'], sorted_data['demo_per_1000'], color='#e74c3c')
    axes[2].set_title('Demographic Updates per 1000 Population')
    axes[2].invert_yaxis()
    
    plt.suptitle('Per-Capita Aadhaar Activity by State (Top 20)', y=1.02, fontsize=14)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '10_per_capita_activity.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: 10_per_capita_activity.png")


def plot_underperforming_districts(district_data):
    """Identify and plot districts with significantly low activity."""
    fig, ax = plt.subplots(figsize=(14, 8))
    
    underperforming = district_data[district_data['underperforming']].copy()
    
    # Filter out districts with very low activity (likely data quality issues or newly created districts)
    # Keep only districts with at least 100 total activity to show meaningful underperformance
    underperforming_meaningful = underperforming[underperforming['total_activity'] >= 100].copy()
    
    underperforming_meaningful['label'] = underperforming_meaningful['district'] + ' (' + underperforming_meaningful['state'] + ')'
    
    # Top 20 most underperforming (with meaningful activity)
    worst = underperforming_meaningful.nsmallest(20, 'zscore')
    
    # Color gradient based on Z-score (more negative = darker red)
    zscore_normalized = (worst['zscore'] - worst['zscore'].min()) / (worst['zscore'].max() - worst['zscore'].min() + 0.001)
    colors = plt.cm.Reds(0.9 - zscore_normalized * 0.5)
    
    ax.barh(worst['label'], worst['total_activity'], color=colors)
    ax.set_xlabel('Total Aadhaar Activity')
    ax.set_title('20 Most Underperforming Districts (Z-score < -1.5 within state)\nPotential candidates for new Aadhaar Seva Kendras')
    ax.invert_yaxis()
    
    # Add Z-score labels
    for i, (idx, row) in enumerate(worst.iterrows()):
        ax.text(row['total_activity'] + 100, i, f'Z={row["zscore"]:.2f}', va='center', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '11_underperforming_districts.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: 11_underperforming_districts.png")
    
    return underperforming


def plot_state_district_heatmap(district_data):
    """Heatmap showing district performance within states."""
    # Count underperforming districts by state
    state_analysis = district_data.groupby('state').agg({
        'district': 'count',
        'underperforming': 'sum',
        'total_activity': 'sum'
    }).reset_index()
    state_analysis.columns = ['state', 'num_districts', 'underperforming_count', 'total_activity']
    state_analysis['underperforming_pct'] = state_analysis['underperforming_count'] / state_analysis['num_districts'] * 100
    
    # Top 20 states by number of underperforming districts
    top_states = state_analysis.nlargest(20, 'underperforming_count')
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    colors = plt.cm.Reds(top_states['underperforming_pct'] / 100)
    bars = ax.barh(top_states['state'], top_states['underperforming_count'], color=colors)
    
    ax.set_xlabel('Number of Underperforming Districts')
    ax.set_title('States with Most Underperforming Districts\n(Districts with Z-score < -1.5)')
    ax.invert_yaxis()
    
    # Add percentage labels
    for bar, pct in zip(bars, top_states['underperforming_pct']):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2, 
                f'{pct:.1f}%', va='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '12_underperforming_by_state.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: 12_underperforming_by_state.png")
    
    return state_analysis


def plot_zscore_distribution(state_data):
    """Distribution of Z-scores showing outliers."""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    z_scores = state_data['total_zscore']
    
    # Histogram
    n, bins, patches = ax.hist(z_scores, bins=20, edgecolor='black', alpha=0.7)
    
    # Color bins by position
    for i, patch in enumerate(patches):
        if bins[i] < -1:
            patch.set_facecolor('#e74c3c')  # Red for low
        elif bins[i] > 1:
            patch.set_facecolor('#2ecc71')  # Green for high
        else:
            patch.set_facecolor('#3498db')  # Blue for average
    
    ax.axvline(x=0, color='black', linestyle='-', linewidth=2, label='Mean')
    ax.axvline(x=-1.5, color='red', linestyle='--', label='Underperforming threshold')
    ax.axvline(x=1.5, color='green', linestyle='--', label='Overperforming threshold')
    
    ax.set_xlabel('Z-Score (Per-Capita Activity)')
    ax.set_ylabel('Number of States')
    ax.set_title('Distribution of Per-Capita Aadhaar Activity Z-Scores')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '13_zscore_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: 13_zscore_distribution.png")


def generate_recommendations(state_data, district_data, underperforming):
    """Generate actionable recommendations based on analysis."""
    recommendations = []
    
    # 1. Identify states needing attention
    low_gap_states = state_data[state_data['service_gap_index'] < 40].sort_values('service_gap_index')
    recommendations.append("=" * 60)
    recommendations.append("RECOMMENDATIONS FOR UIDAI ACTION")
    recommendations.append("=" * 60)
    
    recommendations.append("\n1. PRIORITY STATES FOR INFRASTRUCTURE IMPROVEMENT:")
    for _, row in low_gap_states.head(5).iterrows():
        recommendations.append(f"   - {row['state']}: Service Gap Index = {row['service_gap_index']:.1f}")
        recommendations.append(f"     Per-capita activity is {abs(row['total_zscore']):.2f} std below average")
    
    # 2. Districts needing new centers
    recommendations.append("\n2. DISTRICTS REQUIRING NEW AADHAAR SEVA KENDRAS:")
    for _, row in underperforming.nsmallest(10, 'zscore').iterrows():
        recommendations.append(f"   - {row['district']} ({row['state']}): Activity = {row['total_activity']:,.0f}")
    
    # 3. States with high underperforming district count
    state_underperform = district_data.groupby('state')['underperforming'].sum()
    high_underperform = state_underperform[state_underperform > 5].sort_values(ascending=False)
    
    recommendations.append("\n3. STATES WITH MULTIPLE UNDERSERVED DISTRICTS:")
    for state, count in high_underperform.head(5).items():
        recommendations.append(f"   - {state}: {int(count)} districts below threshold")
    
    # 4. Child enrolment focus
    low_child = state_data[state_data['child_ratio'] < state_data['child_ratio'].median()]
    recommendations.append("\n4. STATES NEEDING CHILD ENROLMENT DRIVES (0-5 years):")
    for _, row in low_child.nsmallest(5, 'child_ratio').iterrows():
        recommendations.append(f"   - {row['state']}: Only {row['child_ratio']:.1f}% child enrolments")
    
    recommendations.append("\n" + "=" * 60)
    recommendations.append("PROPOSED SOLUTION FRAMEWORK")
    recommendations.append("=" * 60)
    recommendations.append("""
1. MOBILE ENROLMENT CAMPS
   - Deploy mobile units to underserved districts
   - Focus on rural areas with low activity-per-district ratios
   
2. SCHOOL-BASED CHILD ENROLMENT DRIVES
   - Partner with schools to increase 0-5 age group coverage
   - Target states with low child enrolment ratios
   
3. INFRASTRUCTURE PLANNING
   - Use Service Gap Index to prioritize new Aadhaar Seva Kendras
   - Focus on states with SGI < 40
   
4. MONITORING DASHBOARD
   - Track district-level Z-scores monthly
   - Alert when districts fall below -1.5 threshold
""")
    
    return recommendations


def main():
    print("="*60)
    print("AADHAAR STATISTICAL ANALYSIS - PHASE 3")
    print("="*60)
    
    # Load data
    state_summary, combined = load_data()
    
    # Calculate metrics
    state_data = calculate_state_metrics(state_summary)
    state_data = calculate_service_gap_index(state_data)
    district_data = calculate_district_metrics(combined)
    
    print("\nGenerating statistical visualizations...")
    
    # Generate plots
    plot_service_gap_ranking(state_data)
    plot_per_capita_comparison(state_data)
    underperforming = plot_underperforming_districts(district_data)
    state_analysis = plot_state_district_heatmap(district_data)
    plot_zscore_distribution(state_data)
    
    # Generate recommendations
    recommendations = generate_recommendations(state_data, district_data, underperforming)
    
    print("\n")
    for rec in recommendations:
        print(rec)
    
    # Save results
    state_data.to_csv(DATA_DIR / "state_service_gap_index.csv", index=False)
    print("\nSaved: state_service_gap_index.csv")
    
    district_data.to_csv(DATA_DIR / "district_analysis.csv", index=False)
    print("Saved: district_analysis.csv")
    
    underperforming.to_csv(DATA_DIR / "underperforming_districts.csv", index=False)
    print(f"Saved: underperforming_districts.csv ({len(underperforming)} districts)")
    
    with open(OUTPUT_DIR / "recommendations.txt", "w") as f:
        f.write("\n".join(recommendations))
    print("Saved: recommendations.txt")
    
    print("\n" + "="*60)
    print("STATISTICAL ANALYSIS COMPLETE!")
    print("="*60)


if __name__ == "__main__":
    main()
