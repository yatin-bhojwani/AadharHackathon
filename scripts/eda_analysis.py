"""
This script generates comprehensive visualizations and insights.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12

# Paths
DATA_DIR = Path(__file__).parent.parent / "data"
OUTPUT_DIR = Path(__file__).parent.parent / "plots"
OUTPUT_DIR.mkdir(exist_ok=True)

def load_data():
    """Load cleaned datasets."""
    print("Loading cleaned datasets...")
    state_summary = pd.read_csv(DATA_DIR / "state_summary.csv")
    state_monthly = pd.read_csv(DATA_DIR / "state_monthly_summary.csv")
    combined = pd.read_csv(DATA_DIR / "combined_district_daily.csv", parse_dates=['date'])
    
    print(f"  State summary: {len(state_summary)} states")
    print(f"  State monthly: {len(state_monthly)} rows")
    print(f"  Combined daily: {len(combined):,} rows")
    return state_summary, state_monthly, combined


def plot_state_total_activity(state_summary):
    """Bar chart of total activity by state."""
    fig, ax = plt.subplots(figsize=(14, 8))
    
    top_states = state_summary.nlargest(20, 'total_activity')
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(top_states)))
    
    bars = ax.barh(top_states['state'], top_states['total_activity'], color=colors)
    ax.set_xlabel('Total Aadhaar Activity (Enrolments + Updates)')
    ax.set_title('Top 20 States by Total Aadhaar Activity (Mar-Dec 2025)')
    ax.invert_yaxis()
    
    # Add value labels
    for bar, val in zip(bars, top_states['total_activity']):
        ax.text(val + max(top_states['total_activity'])*0.01, bar.get_y() + bar.get_height()/2, 
                f'{val:,.0f}', va='center', fontsize=9)
    
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f'{x/1e6:.1f}M'))
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '01_state_total_activity.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: 01_state_total_activity.png")


def plot_activity_breakdown(state_summary):
    """Stacked bar chart showing enrolment vs biometric vs demographic updates."""
    fig, ax = plt.subplots(figsize=(14, 8))
    
    top_states = state_summary.nlargest(15, 'total_activity')
    
    y_pos = range(len(top_states))
    
    ax.barh(y_pos, top_states['enrol_total'], label='New Enrolments', color='#2ecc71')
    ax.barh(y_pos, top_states['bio_total'], left=top_states['enrol_total'], 
            label='Biometric Updates', color='#3498db')
    ax.barh(y_pos, top_states['demo_total'], 
            left=top_states['enrol_total'] + top_states['bio_total'],
            label='Demographic Updates', color='#e74c3c')
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_states['state'])
    ax.invert_yaxis()
    ax.set_xlabel('Activity Count')
    ax.set_title('Aadhaar Activity Breakdown by State (Top 15)')
    ax.legend(loc='lower right')
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f'{x/1e6:.1f}M'))
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '02_activity_breakdown.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: 02_activity_breakdown.png")


def plot_monthly_trends(state_monthly):
    """Line chart showing monthly trends."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    # Aggregate by month
    monthly_agg = state_monthly.groupby('month').agg({
        'enrol_total': 'sum',
        'bio_total': 'sum',
        'demo_total': 'sum'
    }).reset_index()
    
    month_names = {3: 'Mar', 4: 'Apr', 5: 'May', 6: 'Jun', 7: 'Jul', 8: 'Aug', 
                   9: 'Sep', 10: 'Oct', 11: 'Nov', 12: 'Dec'}
    monthly_agg['month_label'] = monthly_agg['month'].map(month_names)
    
    # Enrolment trend
    axes[0].plot(monthly_agg['month_label'], monthly_agg['enrol_total'], 
                 marker='o', linewidth=2, color='#2ecc71')
    axes[0].set_title('New Enrolments by Month')
    axes[0].set_ylabel('Enrolments')
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f'{x/1e6:.1f}M'))
    axes[0].tick_params(axis='x', rotation=45)
    
    # Biometric trend
    axes[1].plot(monthly_agg['month_label'], monthly_agg['bio_total'], 
                 marker='o', linewidth=2, color='#3498db')
    axes[1].set_title('Biometric Updates by Month')
    axes[1].set_ylabel('Updates')
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f'{x/1e6:.1f}M'))
    axes[1].tick_params(axis='x', rotation=45)
    
    # Demographic trend
    axes[2].plot(monthly_agg['month_label'], monthly_agg['demo_total'], 
                 marker='o', linewidth=2, color='#e74c3c')
    axes[2].set_title('Demographic Updates by Month')
    axes[2].set_ylabel('Updates')
    axes[2].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f'{x/1e6:.1f}M'))
    axes[2].tick_params(axis='x', rotation=45)
    
    plt.suptitle('Monthly Aadhaar Activity Trends (2025)', y=1.02, fontsize=14)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '03_monthly_trends.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: 03_monthly_trends.png")


def plot_age_distribution(state_summary):
    """Pie charts showing age group distribution for each activity type."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    colors = ['#3498db', '#2ecc71', '#e74c3c']
    
    # Enrolment age distribution
    enrol_ages = [state_summary['age_0_5'].sum(), 
                  state_summary['age_5_17'].sum(), 
                  state_summary['age_18_greater'].sum()]
    axes[0].pie(enrol_ages, labels=['0-5 years', '5-17 years', '18+ years'], 
                autopct='%1.1f%%', colors=colors, startangle=90)
    axes[0].set_title('New Enrolments\nby Age Group')
    
    # Biometric age distribution
    bio_ages = [state_summary['bio_age_5_17'].sum(), state_summary['bio_age_17_'].sum()]
    axes[1].pie(bio_ages, labels=['5-17 years', '17+ years'], 
                autopct='%1.1f%%', colors=colors[:2], startangle=90)
    axes[1].set_title('Biometric Updates\nby Age Group')
    
    # Demographic age distribution
    demo_ages = [state_summary['demo_age_5_17'].sum(), state_summary['demo_age_17_'].sum()]
    axes[2].pie(demo_ages, labels=['5-17 years', '17+ years'], 
                autopct='%1.1f%%', colors=colors[:2], startangle=90)
    axes[2].set_title('Demographic Updates\nby Age Group')
    
    plt.suptitle('Age Group Distribution Across Activity Types', y=1.02, fontsize=14)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '04_age_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: 04_age_distribution.png")


def plot_weekday_patterns(combined):
    """Bar chart showing activity by day of week."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    weekday_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    
    weekday_data = combined.groupby('weekday_name').agg({
        'bio_total': 'sum',
        'demo_total': 'sum',
        'enrol_total': 'sum'
    }).reindex(weekday_order)
    
    weekday_data['total'] = weekday_data.sum(axis=1)
    
    x = range(len(weekday_order))
    width = 0.25
    
    ax.bar([i - width for i in x], weekday_data['enrol_total'], width, label='Enrolments', color='#2ecc71')
    ax.bar(x, weekday_data['bio_total'], width, label='Biometric', color='#3498db')
    ax.bar([i + width for i in x], weekday_data['demo_total'], width, label='Demographic', color='#e74c3c')
    
    ax.set_xticks(x)
    ax.set_xticklabels(['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'])
    ax.set_ylabel('Activity Count')
    ax.set_title('Aadhaar Activity by Day of Week')
    ax.legend()
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f'{x/1e6:.1f}M'))
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '05_weekday_patterns.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: 05_weekday_patterns.png")


def plot_district_activity_distribution(combined):
    """Histogram showing distribution of activity across districts."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Aggregate by district
    district_totals = combined.groupby(['state', 'district']).agg({
        'enrol_total': 'sum',
        'bio_total': 'sum',
        'demo_total': 'sum'
    }).reset_index()
    
    axes[0].hist(district_totals['enrol_total'], bins=50, color='#2ecc71', alpha=0.7, edgecolor='black')
    axes[0].set_title('Distribution of Enrolments\nAcross Districts')
    axes[0].set_xlabel('Total Enrolments')
    axes[0].set_ylabel('Number of Districts')
    axes[0].axvline(district_totals['enrol_total'].median(), color='red', linestyle='--', label='Median')
    axes[0].legend()
    
    axes[1].hist(district_totals['bio_total'], bins=50, color='#3498db', alpha=0.7, edgecolor='black')
    axes[1].set_title('Distribution of Biometric Updates\nAcross Districts')
    axes[1].set_xlabel('Total Biometric Updates')
    axes[1].set_ylabel('Number of Districts')
    axes[1].axvline(district_totals['bio_total'].median(), color='red', linestyle='--', label='Median')
    axes[1].legend()
    
    axes[2].hist(district_totals['demo_total'], bins=50, color='#e74c3c', alpha=0.7, edgecolor='black')
    axes[2].set_title('Distribution of Demographic Updates\nAcross Districts')
    axes[2].set_xlabel('Total Demographic Updates')
    axes[2].set_ylabel('Number of Districts')
    axes[2].axvline(district_totals['demo_total'].median(), color='red', linestyle='--', label='Median')
    axes[2].legend()
    
    plt.suptitle('Activity Distribution Across ~1000 Districts', y=1.02, fontsize=14)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '06_district_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: 06_district_distribution.png")


def plot_activity_per_district(state_summary):
    """Activity per district ratio by state (infrastructure indicator)."""
    fig, ax = plt.subplots(figsize=(14, 8))
    
    state_summary['activity_per_district'] = state_summary['total_activity'] / state_summary['num_districts']
    top_states = state_summary.nlargest(20, 'activity_per_district')
    
    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(top_states)))
    
    bars = ax.barh(top_states['state'], top_states['activity_per_district'], color=colors)
    ax.set_xlabel('Average Activity per District')
    ax.set_title('Aadhaar Activity Intensity per District\n(Higher = More activity per district)')
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f'{x/1e3:.0f}K'))
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '07_activity_per_district.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: 07_activity_per_district.png")


def plot_child_enrolment_ratio(state_summary):
    """Child enrolment (0-5) as percentage of total enrolments."""
    fig, ax = plt.subplots(figsize=(14, 8))
    
    state_summary['child_ratio'] = (state_summary['age_0_5'] / state_summary['enrol_total'] * 100).fillna(0)
    # Filter only states with meaningful enrolment
    filtered = state_summary[state_summary['enrol_total'] > 10000].nlargest(25, 'child_ratio')
    
    colors = plt.cm.Blues(np.linspace(0.3, 0.9, len(filtered)))
    
    ax.barh(filtered['state'], filtered['child_ratio'], color=colors)
    ax.set_xlabel('Child Enrolment (0-5 years) as % of Total Enrolments')
    ax.set_title('States with Highest Child Aadhaar Enrolment Rate\n(Indicates early-age Aadhaar adoption)')
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    
    # Add percentage labels
    for i, (state, ratio) in enumerate(zip(filtered['state'], filtered['child_ratio'])):
        ax.text(ratio + 1, i, f'{ratio:.1f}%', va='center')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '08_child_enrolment_ratio.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: 08_child_enrolment_ratio.png")


def generate_key_insights(state_summary, state_monthly, combined):
    """Generate a text summary of key insights."""
    insights = []
    
    # 1. Top states
    top_state = state_summary.nlargest(1, 'total_activity').iloc[0]
    insights.append(f"1. HIGHEST ACTIVITY: {top_state['state']} leads with {top_state['total_activity']:,.0f} total Aadhaar activities")
    
    # 2. Enrolment dominated by children
    total_enrol = state_summary['enrol_total'].sum()
    child_enrol = state_summary['age_0_5'].sum()
    child_pct = child_enrol / total_enrol * 100
    insights.append(f"2. CHILD ENROLMENTS: {child_pct:.1f}% of new enrolments are children aged 0-5 ({child_enrol:,.0f} out of {total_enrol:,.0f})")
    
    # 3. Update volumes
    bio_total = state_summary['bio_total'].sum()
    demo_total = state_summary['demo_total'].sum()
    insights.append(f"3. UPDATES VOLUME: Biometric updates ({bio_total:,.0f}) vs Demographic updates ({demo_total:,.0f})")
    
    # 4. Weekend pattern
    weekend_activity = combined[combined['is_weekend'] == True][['bio_total', 'demo_total', 'enrol_total']].sum().sum()
    weekday_activity = combined[combined['is_weekend'] == False][['bio_total', 'demo_total', 'enrol_total']].sum().sum()
    weekend_ratio = weekend_activity / (weekday_activity/5) * 100 / 2
    insights.append(f"4. WEEKEND ACTIVITY: Weekends have {weekend_ratio:.1f}% of weekday activity rate")
    
    # 5. District disparity
    district_data = combined.groupby(['state', 'district']).agg({'enrol_total': 'sum'}).reset_index()
    top_district = district_data.nlargest(1, 'enrol_total').iloc[0]
    bottom_pct = (district_data['enrol_total'] < 1000).mean() * 100
    insights.append(f"5. DISTRICT DISPARITY: {bottom_pct:.1f}% of districts have less than 1,000 enrolments")
    
    # 6. State coverage gaps
    state_summary['activity_per_district'] = state_summary['total_activity'] / state_summary['num_districts']
    low_intensity = state_summary[state_summary['activity_per_district'] < state_summary['activity_per_district'].median()]
    insights.append(f"6. LOW INTENSITY STATES: {len(low_intensity)} states have below-median activity per district")
    
    return insights


def main():
    print("="*60)
    print("AADHAAR EDA - PHASE 2")
    print("="*60 + "\n")
    
    # Load data
    state_summary, state_monthly, combined = load_data()
    
    print("\nGenerating visualizations...")
    
    # Generate all plots
    plot_state_total_activity(state_summary)
    plot_activity_breakdown(state_summary)
    plot_monthly_trends(state_monthly)
    plot_age_distribution(state_summary)
    plot_weekday_patterns(combined)
    plot_district_activity_distribution(combined)
    plot_activity_per_district(state_summary)
    plot_child_enrolment_ratio(state_summary)
    
    print("\n" + "="*60)
    print("KEY INSIGHTS")
    print("="*60)
    
    insights = generate_key_insights(state_summary, state_monthly, combined)
    for insight in insights:
        print(insight)
    
    # Save insights to file
    with open(OUTPUT_DIR / 'key_insights.txt', 'w') as f:
        f.write("AADHAAR DATA KEY INSIGHTS\n")
        f.write("="*50 + "\n\n")
        for insight in insights:
            f.write(insight + "\n\n")
    
    print("\n" + "="*60)
    print("EDA COMPLETE!")
    print("="*60)
    print(f"\nAll plots saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
