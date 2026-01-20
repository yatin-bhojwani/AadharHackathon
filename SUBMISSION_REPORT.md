# Aadhaar Regional Infrastructure Gap Analysis
## UIDAI Hackathon Submission - January 2026

**Team Members:**

**Ritika Batra**  
IIT Kanpur | B.Tech Electrical Engineering

**Yatin Preetam Bhojwani**  
IIT Kanpur | B.S. Statistics and Data Science

**Project Links:**

**Dashboard:** [aadhar-hackathon-flax.vercel.app](https://aadhar-hackathon-flax.vercel.app/)

**GitHub Repository:** [github.com/yatin-bhojwani/AadharHackathon](https://github.com/yatin-bhojwani/AadharHackathon)

---

# 1. Problem Statement and Approach

## 1.1 Problem Definition

**Problem Statement**: Identify districts and states in India with disproportionately low Aadhaar enrolment and update activity, which may indicate potential service accessibility issues or infrastructure gaps in the Aadhaar ecosystem.

Despite India's near-universal Aadhaar coverage, significant disparities exist in the accessibility and utilization of Aadhaar services across different regions. Some areas experience consistently lower enrolment rates for children, fewer biometric/demographic updates, and reduced overall service utilization. These patterns may indicate:

- **Insufficient Aadhaar Seva Kendras** in certain regions
- **Geographic or infrastructural barriers** to accessing services
- **Awareness gaps** about child enrolment benefits
- **Seasonal or operational constraints** affecting service delivery

> **Note**: An interactive dashboard for visualization of key data and graphs has also been created. The link is available on the cover page.

## 1.2 Proposed Analytical Approach

Our approach employs a multi-phase analytical framework:

1. **Data Preparation & Cleaning**: Standardization of state names, temporal feature engineering, and quality validation
2. **Exploratory Data Analysis (EDA)**: Comprehensive univariate, bivariate, and temporal analysis to understand data distributions
3. **Statistical Analysis**: Development of a composite **Service Gap Index (SGI)** using Z-score normalization and weighted metrics
4. **Actionable Recommendations**: Identification of priority regions for infrastructure deployment

### Key Innovation: Service Gap Index (SGI)

We developed a novel composite metric that combines:
- Per-capita activity rates (normalized against state population)
- Child enrolment ratios (0-5 age group coverage)
- District-level activity density (infrastructure proxy)

This enables objective, data-driven prioritization of regions requiring intervention.

---

# 2. Datasets Used

## 2.1 Data Source

All datasets were provided by UIDAI as part of the hackathon challenge. The data represents Aadhaar enrolment and update activity at the pincode level across India.

## 2.2 Dataset Overview

| Dataset | Records | File Size | Time Period |
|---------|---------|-----------|-------------|
| Biometric Updates | 1,861,108 | ~80 MB | Mar-Dec 2025 |
| Demographic Updates | 2,071,700 | ~90 MB | Mar-Dec 2025 |
| New Enrolments | 1,006,029 | ~45 MB | Mar-Dec 2025 |
| **Total** | **4,938,837** | **~215 MB** | **10 months** |

## 2.3 Column Descriptions

### Biometric Updates Dataset
| Column | Data Type | Description |
|--------|-----------|-------------|
| `date` | Date (DD-MM-YYYY) | Date of biometric update activity |
| `state` | String | State/UT name |
| `district` | String | District name |
| `pincode` | String | 6-digit postal code |
| `bio_age_5_17` | Integer | Biometric updates for age group 5-17 years |
| `bio_age_17_` | Integer | Biometric updates for age group 17+ years |

### Demographic Updates Dataset
| Column | Data Type | Description |
|--------|-----------|-------------|
| `date` | Date (DD-MM-YYYY) | Date of demographic update activity |
| `state` | String | State/UT name |
| `district` | String | District name |
| `pincode` | String | 6-digit postal code |
| `demo_age_5_17` | Integer | Demographic updates for age group 5-17 years |
| `demo_age_17_` | Integer | Demographic updates for age group 17+ years |

### Enrolment Dataset
| Column | Data Type | Description |
|--------|-----------|-------------|
| `date` | Date (DD-MM-YYYY) | Date of new enrolment |
| `state` | String | State/UT name |
| `district` | String | District name |
| `pincode` | String | 6-digit postal code |
| `age_0_5` | Integer | New enrolments for age group 0-5 years |
| `age_5_17` | Integer | New enrolments for age group 5-17 years |
| `age_18_greater` | Integer | New enrolments for age group 18+ years |

## 2.4 Geographic Coverage

- **States/UTs Covered**: 36 (all states and union territories of India)
- **Unique Districts**: ~985
- **Unique Pincodes**: ~19,700

---

# 3. Methodology

## 3.1 Data Preprocessing Pipeline

### Step 1: Data Loading and Concatenation

Multiple CSV files per dataset were loaded and concatenated to create unified dataframes.

```python
def load_csv_files(folder_name: str) -> pd.DataFrame:
    """Load and concatenate all CSV files from a folder."""
    folder_path = DATA_DIR / folder_name
    csv_files = list(folder_path.glob("*.csv"))
    
    dfs = []
    for f in csv_files:
        df = pd.read_csv(f)
        dfs.append(df)
    
    combined = pd.concat(dfs, ignore_index=True)
    return combined
```

### Step 2: State Name Standardization

The raw data contained multiple variations of state names that required normalization:

| Issue Type | Example | Resolution |
|------------|---------|------------|
| Case variations | "andhra pradesh" → "Andhra Pradesh" | Title case standardization |
| Legacy names | "Orissa" → "Odisha" | Current official name |
| Symbol variations | "Jammu & Kashmir" → "Jammu and Kashmir" | Consistent formatting |
| Merged UTs | "Dadra and Nagar Haveli", "Daman and Diu" | Consolidated to "DNH and Daman Diu" |
| Invalid entries | "10000", "state" | Filtered out |

```python
STATE_MAPPING = {
    'andhra pradesh': 'Andhra Pradesh',
    'odisha': 'Odisha',
    'Orissa': 'Odisha',
    'Uttaranchal': 'Uttarakhand',
    'Pondicherry': 'Puducherry',
    'Jammu & Kashmir': 'Jammu and Kashmir',
    'Dadra and Nagar Haveli': 'DNH and Daman Diu',
    'Daman and Diu': 'DNH and Daman Diu',
    'Dadra and Nagar Haveli and Daman and Diu': 'DNH and Daman Diu',
    'Chhatisgarh': 'Chhattisgarh',
    # ... additional mappings
}

INVALID_STATES = {'10000', '0', '', 'state', 'State', 'NA', 'null'}
```

**Result**: 41,127 rows standardized across all datasets.

### Step 3: Date Parsing and Temporal Feature Engineering

Dates were parsed and enriched with temporal features for time-series analysis:

```python
def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    df['date'] = pd.to_datetime(df['date'], format='%d-%m-%Y', errors='coerce')
    
    # Temporal features
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['month_name'] = df['date'].dt.month_name()
    df['weekday'] = df['date'].dt.dayofweek
    df['weekday_name'] = df['date'].dt.day_name()
    df['is_weekend'] = df['weekday'].isin([5, 6])
    
    return df
```

### Step 4: Data Aggregation

Data was aggregated at multiple levels for different analyses:

1. **Pincode-Date Level**: Original granularity (4.9M rows)
2. **District-Date Level**: For district-level temporal analysis (96,124 rows)
3. **State-Month Level**: For trend analysis (369 rows)
4. **State Summary Level**: For ranking and SGI calculation (36 rows)

## 3.2 Statistical Methodology

### Z-Score Analysis

Z-scores quantify how many standard deviations a data point deviates from the group mean:

**Z = (X - μ) / σ**

Where X is the observed value, μ is the population mean, and σ is the standard deviation.

#### Z-Score Interpretation

| Z-Score Range | Interpretation | Application |
|---------------|----------------|----------------|
| Z < -2.0 | Extremely below average (bottom 2.3%) | Critical service gap requiring immediate intervention |
| -2.0 ≤ Z < -1.5 | Significantly below average (bottom 6.7%) | High-priority underperforming region |
| -1.5 ≤ Z < -1.0 | Moderately below average | Worth monitoring for potential issues |
| -1.0 ≤ Z ≤ 1.0 | Normal range (68% of data) | Typical performance |
| 1.0 < Z ≤ 1.5 | Moderately above average | Good performance |
| Z > 1.5 | Significantly above average (top 6.7%) | Strong service delivery |

**Threshold Selection**: Z < -1.5 was chosen as the underperformance threshold to identify the bottom ~7% of performers—a meaningful subset for targeted intervention.

#### Two-Level Z-Score Application

1. **State-Level Z-Scores**: Per-capita Aadhaar activity compared against national average, normalizing for population differences.

2. **District-Level Z-Scores (Within-State)**: Each district compared against its own state's average, isolating local infrastructure issues from state-wide factors.

```python
# State-level Z-score: per-capita activity across all states
from scipy import stats
state_data['total_zscore'] = stats.zscore(state_data['total_per_1000'])

# District-level Z-score: activity relative to own state's average
def calculate_within_state_zscore(group):
    if len(group) < 3:  # Avoid unreliable statistics for very small groups
        return 0
    return stats.zscore(group['total_activity'])

district_data['zscore'] = district_data.groupby('state')['total_activity'].transform(
    calculate_within_state_zscore
)
```

---

### Service Gap Index (SGI): A Novel Composite Metric

While Z-scores identify outliers for individual metrics, real-world service gaps are multidimensional. A state might have adequate overall activity but neglect child enrolments, or have good average numbers that mask extreme district-level disparities. To capture this complexity, we developed the **Service Gap Index (SGI)**—a weighted composite score ranging from 0 (most underserved) to 100 (best served).

#### Components of the Service Gap Index

The SGI integrates three complementary indicators:

**Component 1: Per-Capita Activity Score (Weight: 50%)**

This is the normalized Z-score of per-1000-population Aadhaar activity. It measures the intensity of service utilization relative to population, directly indicating whether residents are accessing services at expected rates. We assign this the highest weight because it most directly answers our core question: "Are people getting served?"

*Transformation*: Raw Z-scores (which can be negative) are rescaled to a 0-100 scale using min-max normalization:

Activity Score = ((Z - Zmin) / (Zmax - Zmin)) × 100

**Component 2: Child Enrolment Coverage Score (Weight: 25%)**

This measures the proportion of new enrolments that are children aged 0-5 years. High child enrolment indicates proactive service delivery—hospitals enrolling newborns, awareness among parents, and accessible centers for families. Low child ratios suggest either awareness gaps or accessibility barriers that disproportionately affect families with young children.

*Calculation*: Child Ratio = (Enrolments age 0-5) / (Total Enrolments) × 100

**Component 3: District Infrastructure Density Score (Weight: 25%)**

This measures the average activity per district within a state. A state with high total activity but many inactive districts may have services concentrated in urban centers, leaving rural areas underserved. High activity-per-district suggests more evenly distributed infrastructure.

*Calculation*: Density = Total State Activity / Number of Districts

#### Composite Index Formula

**SGI = (Activity Score × 0.50) + (Child Score × 0.25) + (Density Score × 0.25)**

```python
def calculate_service_gap_index(state_data):
    # Normalize each component to 0-100 scale
    
    # Component 1: Per-capita activity (50% weight)
    min_z, max_z = state_data['total_zscore'].min(), state_data['total_zscore'].max()
    state_data['activity_score'] = (state_data['total_zscore'] - min_z) / (max_z - min_z) * 100
    
    # Component 2: Child enrolment ratio (25% weight)
    state_data['child_ratio'] = (state_data['age_0_5'] / state_data['enrol_total']) * 100
    state_data['child_score'] = (state_data['child_ratio'] / state_data['child_ratio'].max()) * 100
    
    # Component 3: Activity per district (25% weight)  
    min_d, max_d = state_data['activity_per_district'].min(), state_data['activity_per_district'].max()
    state_data['density_score'] = (state_data['activity_per_district'] - min_d) / (max_d - min_d) * 100
    
    # Weighted composite
    state_data['service_gap_index'] = (
        state_data['activity_score'] * 0.50 +
        state_data['child_score'] * 0.25 +
        state_data['density_score'] * 0.25
    )
    
    return state_data
```

#### Rationale for Component Weights

| Component | Weight | Justification |
|-----------|--------|---------------|
| Per-capita Activity | 50% | Primary indicator of overall service access; directly measures whether residents are using Aadhaar services at expected rates |
| Child Enrolment | 25% | Leading indicator of proactive outreach; low child enrolments today mean update backlogs in 5-10 years |
| District Density | 25% | Equity measure ensuring services aren't concentrated in select districts, leaving others underserved |

#### Interpretation Guidelines

| SGI Range | Classification | Recommended Action |
|-----------|----------------|-------------------|
| 0-25 | Critical Gap | Immediate infrastructure deployment, mobile camps |
| 25-40 | Significant Gap | Priority for new Aadhaar Seva Kendras |
| 40-60 | Moderate Gap | Targeted improvements, monitoring |
| 60-80 | Adequate | Routine operations, efficiency optimization |
| 80-100 | Well-Served | Best practices to share with underperforming regions |

---

# 4. Data Analysis and Visualization

## 4.1 Key Findings Summary

| Finding | Value | Implication |
|---------|-------|-------------|
| Total Aadhaar Activities | 124.5 Million | High overall utilization |
| Top State | Uttar Pradesh (19.1M) | Population-proportional activity |
| Child Enrolment Rate | 65.3% of new enrolments | Strong early-age adoption |
| Underperforming Districts | 13 identified | Immediate intervention needed |
| Priority States | 5 with SGI < 25 | Infrastructure expansion required |

## 4.2 Exploratory Data Analysis

### 4.2.1 State-wise Activity Distribution

![Top 20 States by Total Activity](01_state_total_activity.png)

**Analysis**: Uttar Pradesh leads with 19.1M activities, followed by Maharashtra (11.2M) and Bihar (9.8M). Activity broadly correlates with state population, but per-capita analysis reveals disparities.

### 4.2.2 Activity Type Breakdown

![Activity Breakdown by State](02_activity_breakdown.png)

**Analysis**: Biometric updates constitute the largest share (55%) of all activities, followed by demographic updates (39%) and new enrolments (6%). This distribution reflects the mature nature of Aadhaar with most residents already enrolled.

### 4.2.3 Monthly Trends

![Monthly Trends](03_monthly_trends.png)

**Analysis**: 
- Enrolments show seasonal variation with peaks in September-November
- Biometric updates remain relatively stable throughout the year
- Demographic updates show gradual increase towards year-end

### 4.2.4 Age Group Distribution

![Age Distribution](04_age_distribution.png)

**Key Insight**: 65.3% of new enrolments are children aged 0-5 years, indicating strong institutional adoption (hospital/birth registration linkages).

### 4.2.5 Weekday Patterns

![Weekday Patterns](05_weekday_patterns.png)

**Analysis**: Weekend activity (133.1% of weekday rate) exceeds weekdays, suggesting strong demand for weekend services. This indicates potential understaffing during peak demand periods.

### 4.2.6 District Activity Distribution

![District Distribution](06_district_distribution.png)

**Analysis**: Activity distribution is heavily right-skewed, with:
- Median enrolment per district: ~3,000
- 33.5% of districts have fewer than 1,000 enrolments
- Top 10% of districts account for 45% of total activity

## 4.3 Statistical Analysis Results

### 4.3.1 Service Gap Index Ranking

![Service Gap Index](09_service_gap_index.png)

**Priority States (SGI < 25)**:
1. Nagaland (SGI: 17.4)
2. Meghalaya (SGI: 18.4)
3. Ladakh (SGI: 20.0)
4. Arunachal Pradesh (SGI: 20.5)
5. Sikkim (SGI: 21.9)

### 4.3.2 Per-Capita Activity Comparison

![Per Capita Activity](10_per_capita_activity.png)

**Analysis**: When normalized by population, smaller states like Delhi, Chandigarh, and Goa show higher per-capita activity, while larger states like Bihar and Uttar Pradesh have lower rates despite high absolute numbers.

### 4.3.3 Underperforming Districts

![Underperforming Districts](11_underperforming_districts.png)

**Understanding Within-State Z-Scores**: The visualization above shows districts that perform significantly below their state's average (Z-score < -1.5). A district with a Z-score of -2.0 means its activity is 2 standard deviations below the state average—placing it in the bottom 2.3% of that state's districts. This within-state comparison is critical because it accounts for varying baseline activity levels across states.

**Key Observations from Underperforming District Analysis**:

1. **Madhya Pradesh Cluster**: Six of the top underperforming districts are in Madhya Pradesh (Pandhurna, Ashoknagar, Niwari, Mauganj, Maihar), suggesting a systemic infrastructure gap in this state rather than isolated incidents.

2. **Newly Formed Districts**: Several underperforming districts (Niwari, Mauganj, Maihar) were recently carved from larger districts. These typically lack established Aadhaar infrastructure and require targeted intervention.

3. **Kerala Outlier**: Kasargod, despite being in the high-performing state of Kerala, shows significant underperformance (Z = -2.1). This highlights that even well-served states can have pockets requiring attention—a pattern that would be missed by state-level analysis alone.

4. **Activity Magnitude**: Districts range from ~1,000 to ~13,000 total activities. While absolute numbers vary, all are significantly below their state peers, indicating capacity constraints rather than low population.

| District | State | Total Activity | Z-Score | Likely Cause |
|----------|-------|----------------|---------|--------------|
| Kasargod | Kerala | 4,322 | -2.1 | Remote northern district, limited centers |
| Pandhurna | Madhya Pradesh | 1,296 | -1.9 | Newly formed district, infrastructure gap |
| Ashoknagar | Madhya Pradesh | 3,011 | -1.8 | Rural area, poor connectivity |
| Niwari | Madhya Pradesh | 4,176 | -1.7 | Created in 2018, still developing |
| Mauganj | Madhya Pradesh | 5,585 | -1.6 | Recent district, limited awareness |
| Maihar | Madhya Pradesh | 5,956 | -1.6 | Recent district, infrastructure gap |

### 4.3.4 States with Multiple Underserved Districts

![Underperforming by State](12_underperforming_by_state.png)

**Madhya Pradesh has 7 underperforming districts**—the highest concentration of service gaps in any state. This pattern suggests a need for state-level intervention rather than addressing districts individually. The recent creation of multiple new districts in MP (2018-2020) without proportional infrastructure expansion likely contributes to this gap.

### 4.3.5 Z-Score Distribution

![Z-Score Distribution](13_zscore_distribution.png)

**Distribution Analysis**: The Z-score distribution shows a slight left skew, with more states falling below the mean than above. This indicates a pattern where underperformance is more common than overperformance—suggesting room for systematic improvement across the Aadhaar ecosystem.

## 4.4 Child Enrolment Gap Analysis

![Child Enrolment Ratio](08_child_enrolment_ratio.png)

**States with lowest child (0-5) enrolment ratios**:
1. Meghalaya: 19.3%
2. Nagaland: 28.9%
3. Manipur: 38.2%
4. Bihar: 43.1%
5. Arunachal Pradesh: 45.1%

These states require targeted child enrolment drives through school and healthcare partnerships.

---

# 5. Solution Framework

## Overview

Based on the analysis, a three-tier intervention strategy is proposed targeting the identified service gaps. Each recommendation is directly tied to findings from the data analysis, ensuring evidence-based resource allocation.

---

## 5.1 Immediate Actions (0-6 Months)

### 5.1.1 Mobile Aadhaar Enrolment Camps

**Problem Identified**: 13 districts with Z-score < -1.5 have significantly lower activity than their state peers, indicating infrastructure gaps.

**Proposed Solution**: Deploy mobile Aadhaar enrolment units to underserved districts on a rotating basis.

**Implementation Details**:

| Priority Tier | Districts | Frequency | Rationale |
|--------------|-----------|-----------|-----------|
| **Tier 1 (Critical)** | Pandhurna, Ashoknagar, Niwari (MP) | Weekly camps | Z-score < -1.7, lowest absolute activity |
| **Tier 2 (High)** | Kasargod (Kerala), Mauganj, Maihar (MP) | Bi-weekly camps | Z-score -1.5 to -1.7 |
| **Tier 3 (Moderate)** | Remaining underperforming districts | Monthly camps | Supplement existing infrastructure |

**Expected Outcomes**:
- Increase district-level activity by 30-50% within 6 months
- Reduce within-state Z-score disparity by 0.5 standard deviations
- Process approximately 500-1,000 enrolments/updates per camp

**Resource Requirements**:
- 3 mobile units dedicated to Madhya Pradesh (7 underperforming districts)
- 1 mobile unit for Kerala (covering Kasargod and surrounding areas)
- Estimated cost: ₹25-30 lakh per unit annually (approximate, based on vehicle lease, equipment, and 2-operator staffing costs)

---

### 5.1.2 Weekend and Extended Hours Operations

**Problem Identified**: Weekend activity is 133% of average weekday activity, indicating high demand during non-working hours that current capacity may not fully meet.

**Proposed Solution**: Expand weekend operations and introduce evening slots at existing Aadhaar Seva Kendras.

**Implementation Details**:
- **Saturday Operations**: Full-day operations at all centers in SGI < 40 states
- **Sunday Operations**: Half-day operations at high-traffic centers (top 20% by activity)
- **Extended Weekday Hours**: 6:00 PM - 8:00 PM slots in urban centers (Delhi, Mumbai, Bengaluru, Chennai)
- **Appointment System**: Implement online booking to reduce wait times and manage peak loads

**Target States** (based on SGI and weekend demand analysis):
1. Nagaland (SGI: 17.4)
2. Meghalaya (SGI: 18.4)
3. Ladakh (SGI: 20.0)
4. Arunachal Pradesh (SGI: 20.5)
5. Sikkim (SGI: 21.9)

**Expected Outcomes**:
- 20-30% increase in service capacity without new infrastructure
- Reduced queue times from average 45 minutes to under 20 minutes
- Improved accessibility for working professionals who cannot visit during weekdays

---

### 5.1.3 Targeted Communication Campaign

**Problem Identified**: States like Meghalaya (19.3% child enrolment) and Nagaland (28.9%) show significantly lower child Aadhaar adoption compared to the national average (65.3%).

**Proposed Solution**: Launch awareness campaigns emphasizing benefits of early Aadhaar enrolment.

**Key Messages**:
1. "Aadhaar for Infants" - Hospital-based messaging for newborn registration
2. "School Ready with Aadhaar" - Linking Aadhaar to school admission processes
3. "Benefits Begin with Aadhaar" - Highlighting LPG subsidy, ration card, and scholarship linkages

**Channels**:
- Anganwadi worker training (reaching 1.4 million centers)
- Hospital and maternity ward posters
- Regional language radio spots in underperforming states
- SMS campaigns to Mobile Number linked with Mother's Aadhaar

---

## 5.2 Medium-Term Initiatives (6-18 Months)

### 5.2.1 Infrastructure Expansion in Madhya Pradesh

**Problem Identified**: Madhya Pradesh has 7 underperforming districts—the highest concentration in any state. Multiple newly created districts (2018-2020) lack adequate Aadhaar infrastructure.

**Proposed Solution**: State-specific infrastructure development plan for Madhya Pradesh.

**Recommended New Aadhaar Seva Kendras**:

| District | Current Activity | Required Centers | Location Priority |
|----------|-----------------|------------------|-------------------|
| Pandhurna | 1,296 | 2-3 | Rural blocks with lowest coverage |
| Ashoknagar | 3,011 | 2 | Town center + major village cluster |
| Niwari | 4,176 | 2 | District HQ + Orchha (tourist town) |
| Mauganj | 5,585 | 1-2 | Block headquarters |
| Maihar | 5,956 | 1-2 | Near Maihar temple (high footfall area) |

**Estimated Investment**: 10-12 new permanent centers (approximate cost: ₹2-3 crore capital expenditure + ₹1 crore annual operating costs, based on typical Aadhaar Seva Kendra setup costs).

**Partnership Model**: Public-Private Partnership with CSC (Common Service Centers) network for faster deployment.

---

### 5.2.2 Child Enrolment Acceleration Program

**Problem Identified**: Five states have child enrolment ratios below 50%: Meghalaya (19.3%), Nagaland (28.9%), Manipur (38.2%), Bihar (43.1%), and Arunachal Pradesh (45.1%).

**Proposed Solution**: Multi-pronged child enrolment initiative.

**Hospital Integration Program**:
- Install Aadhaar enrolment stations in government hospital maternity wards
- Link Aadhaar generation to birth registration workflow
- Target: 100 hospitals across 5 priority states within 12 months

**School Enrolment Camps**:
- Partner with State Education Departments to conduct school-based camps
- Target all government primary schools in priority states
- Frequency: Annual camp before academic session (April-May)
- Estimated reach: 5 million children aged 5-14 in priority states

**Anganwadi Partnership**:
- Train Anganwadi workers as Aadhaar enrollment assistants
- Equip high-traffic centers with basic enrollment devices
- Target: 50,000 Anganwadis in priority states

**Expected Outcomes**:
- Increase child enrolment ratio to >60% in all states within 18 months
- Reduce future biometric update backlog as children reach adolescence
- Improved last-mile delivery for child welfare schemes (mid-day meals, scholarships)

---

### 5.2.3 Northeast India Special Initiative

**Problem Identified**: Four of five lowest-SGI states are in the Northeast (Nagaland, Meghalaya, Arunachal Pradesh, Sikkim), facing unique geographic and demographic challenges.

**Proposed Solution**: Customized intervention for Northeast Region.

**Key Components**:

1. **Helicopter-Based Mobile Camps**: For remote districts with limited road connectivity (Arunachal Pradesh, Sikkim)

2. **Tribal Community Engagement**: 
   - Partner with traditional village councils for awareness
   - Multilingual support (Khasi, Garo, Naga languages)
   - Culturally sensitive communication avoiding Aadhaar misconceptions

3. **Seasonal Accessibility Planning**:
   - Pre-monsoon intensive camps (March-May) before roads become impassable
   - Post-harvest camps (November-December) when farmers are available

4. **Army and Paramilitary Coordination**: For border districts, coordinate with ITBP/Assam Rifles for logistics support

**Target**: Increase Northeast region SGI average from 20.0 to 40.0 within 18 months.

---

## 5.3 Long-Term Strategy (18-36 Months)

### 5.3.1 Real-Time Monitoring Dashboard

**Objective**: Operationalize the Service Gap Index and Z-score framework as a continuous monitoring tool.

**Dashboard Features**:

| Feature | Description | Update Frequency |
|---------|-------------|------------------|
| **State SGI Tracker** | Color-coded map showing current SGI for all states | Monthly |
| **District Z-Score Monitor** | Heatmap of underperforming districts | Weekly |
| **Alert System** | Automatic flag when district Z-score falls below -1.5 | Real-time |
| **Trend Analysis** | 6-month rolling trends for key metrics | Monthly |
| **Capacity Utilization** | Center-level activity vs. capacity metrics | Daily |

**Technical Implementation**:
- Integration with existing UIDAI data pipelines
- Role-based access for regional heads and district coordinators
- Mobile app for field officers to report issues

**Expected Benefits**:
- Early detection of emerging service gaps
- Evidence-based resource reallocation
- Performance accountability at district level

---

### 5.3.2 Predictive Demand Modeling

**Objective**: Use historical patterns to anticipate demand surges and preposition resources.

**Key Predictions from Our Analysis**:

1. **Seasonal Patterns**: September-November shows peak enrolment activity (school admission season)
2. **Weekend Surge**: Expect 33% higher demand on weekends
3. **Child Update Cycle**: Children enrolled at age 5-17 will require biometric updates by age 15-17; current 0-5 cohort will drive update demand in 2030-2035

**Recommended Actions**:
- Pre-deploy additional operators during September-November
- Scale weekend capacity annually based on demand trends
- Plan biometric update infrastructure based on child enrolment cohort projections

---

### 5.3.3 Continuous SGI Improvement Program

**Objective**: Establish a formal process for reducing service gaps across all states.

**Proposed Structure**:

1. **Annual SGI Review**: Mandatory review of all states with SGI < 60
2. **Improvement Targets**: States must improve SGI by minimum 10 points annually
3. **Best Practice Sharing**: States with SGI > 80 to mentor underperforming states
4. **Resource Allocation Link**: Infrastructure budget allocation weighted by improvement needs

**Governance**:
- Quarterly review meetings chaired by UIDAI Regional Directors
- Annual report to Ministry of Electronics and IT
- Public dashboard for transparency and accountability

---

## 5.4 Implementation Roadmap Summary

| Timeline | Initiative | Primary Target | Success Metric |
|----------|------------|----------------|----------------|
| **Month 1-3** | Mobile camps in critical districts | 6 MP districts | 500+ enrolments per camp |
| **Month 3-6** | Weekend operations expansion | 5 lowest-SGI states | 20% capacity increase |
| **Month 6-12** | Hospital integration for child enrolment | 100 hospitals | Child ratio >50% in all states |
| **Month 12-18** | New Aadhaar Seva Kendras in MP | 10-12 centers | Reduce MP underperforming districts from 7 to 2 |
| **Month 18-24** | Northeast special initiative | 4 NE states | Regional SGI from 20 to 40 |
| **Month 24-36** | Monitoring dashboard + predictive modeling | All states | Real-time gap detection |

---

# 6. Code Appendix

## 6.1 Data Preparation Script

```python
"""
Aadhaar Hackathon - Phase 1: Data Preparation
"""

import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path("./data")

STATE_MAPPING = {
    'andhra pradesh': 'Andhra Pradesh',
    'odisha': 'Odisha',
    'tamilnadu': 'Tamil Nadu',
    'west bengal': 'West Bengal',
    'uttar pradesh': 'Uttar Pradesh',
    'madhya pradesh': 'Madhya Pradesh',
    'ODISHA': 'Odisha',
    'Orissa': 'Odisha',
    'Uttaranchal': 'Uttarakhand',
    'Pondicherry': 'Puducherry',
    'Andaman & Nicobar Islands': 'Andaman and Nicobar Islands',
    'Jammu & Kashmir': 'Jammu and Kashmir',
    'Dadra & Nagar Haveli': 'DNH and Daman Diu',
    'Daman & Diu': 'DNH and Daman Diu',
    'Dadra and Nagar Haveli and Daman and Diu': 'DNH and Daman Diu',
    'Dadra and Nagar Haveli': 'DNH and Daman Diu',
    'Daman and Diu': 'DNH and Daman Diu',
    'Chhatisgarh': 'Chhattisgarh',
}

INVALID_STATES = {'10000', '0', '', 'state', 'State', 'STATE', 'NA', 'N/A', 'null', 'None'}


def load_csv_files(folder_name: str) -> pd.DataFrame:
    folder_path = DATA_DIR / folder_name
    csv_files = list(folder_path.glob("*.csv"))
    dfs = [pd.read_csv(f) for f in csv_files]
    return pd.concat(dfs, ignore_index=True)


def standardize_state_names(df: pd.DataFrame) -> pd.DataFrame:
    df['state_original'] = df['state']
    df['state'] = df['state'].replace(STATE_MAPPING)
    return df


def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    df['date'] = pd.to_datetime(df['date'], format='%d-%m-%Y', errors='coerce')
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['month_name'] = df['date'].dt.month_name()
    df['day'] = df['date'].dt.day
    df['weekday'] = df['date'].dt.dayofweek
    df['weekday_name'] = df['date'].dt.day_name()
    df['is_weekend'] = df['weekday'].isin([5, 6])
    return df


def clean_dataset(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    df = df[df['state'] != 'state'].copy()
    df = standardize_state_names(df)
    df = df[~df['state'].isin(INVALID_STATES)]
    df = parse_dates(df)
    
    numeric_cols = [c for c in df.columns if c not in 
                    ['date', 'state', 'state_original', 'district', 'pincode',
                     'year', 'month', 'month_name', 'day', 'weekday', 
                     'weekday_name', 'week_of_year', 'is_weekend']]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)
    
    df['pincode'] = df['pincode'].astype(str)
    df = df.dropna(subset=['date'])
    
    return df
```

## 6.2 Statistical Analysis Script

```python
"""
Aadhaar Hackathon - Phase 3: Statistical Analysis
"""

import pandas as pd
import numpy as np
from scipy import stats

# Population estimates for per-capita calculations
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
    # ... (complete list in source code)
}


def calculate_state_metrics(state_summary):
    state_summary['population'] = state_summary['state'].map(STATE_POPULATION)
    has_pop = state_summary[state_summary['population'].notna()].copy()
    
    # Per-1000 population rates
    has_pop['enrol_per_1000'] = has_pop['enrol_total'] / has_pop['population'] * 1000
    has_pop['bio_per_1000'] = has_pop['bio_total'] / has_pop['population'] * 1000
    has_pop['demo_per_1000'] = has_pop['demo_total'] / has_pop['population'] * 1000
    has_pop['total_per_1000'] = has_pop['total_activity'] / has_pop['population'] * 1000
    
    # Z-scores
    has_pop['total_zscore'] = stats.zscore(has_pop['total_per_1000'])
    has_pop['activity_per_district'] = has_pop['total_activity'] / has_pop['num_districts']
    
    return has_pop


def calculate_service_gap_index(state_data):
    # Activity Score (0-100)
    min_z, max_z = state_data['total_zscore'].min(), state_data['total_zscore'].max()
    state_data['activity_score'] = (state_data['total_zscore'] - min_z) / (max_z - min_z) * 100
    
    # Child Coverage Score (0-100)
    state_data['child_ratio'] = (state_data['age_0_5'] / 
                                  state_data['enrol_total'].replace(0, np.nan) * 100).fillna(0)
    state_data['child_score'] = (state_data['child_ratio'] / 
                                  state_data['child_ratio'].max()) * 100
    
    # District Density Score (0-100)
    min_d, max_d = state_data['activity_per_district'].min(), state_data['activity_per_district'].max()
    state_data['density_score'] = (state_data['activity_per_district'] - min_d) / (max_d - min_d) * 100
    
    # Composite SGI (weighted)
    state_data['service_gap_index'] = (
        state_data['activity_score'] * 0.50 +
        state_data['child_score'] * 0.25 +
        state_data['density_score'] * 0.25
    )
    
    return state_data


def calculate_district_metrics(combined):
    district_data = combined.groupby(['state', 'district']).agg({
        'enrol_total': 'sum',
        'bio_total': 'sum',
        'demo_total': 'sum',
        'date': 'nunique'
    }).reset_index()
    district_data.columns = ['state', 'district', 'enrol_total', 'bio_total', 'demo_total', 'active_days']
    district_data['total_activity'] = (district_data['enrol_total'] + 
                                        district_data['bio_total'] + 
                                        district_data['demo_total'])
    
    # Within-state Z-scores
    def state_zscore(group):
        if len(group) < 3:
            group['zscore'] = 0
        else:
            group['zscore'] = stats.zscore(group['total_activity'])
        return group
    
    district_data = district_data.groupby('state', group_keys=False).apply(state_zscore)
    district_data['underperforming'] = district_data['zscore'] < -1.5
    
    return district_data
```

---

# 7. Conclusion

This analysis has successfully identified regional infrastructure gaps in India's Aadhaar ecosystem through a data-driven approach. The **Service Gap Index (SGI)** provides a quantifiable, objective metric for prioritizing resource allocation.

**Key Deliverables**:
1. Identified **5 priority states** requiring immediate attention (SGI < 25)
2. Flagged **13 specific districts** for new Aadhaar Seva Kendras
3. Highlighted **5 states needing child enrolment drives**
4. Provided actionable recommendations with clear timelines

The methodology is reproducible and can be operationalized as a continuous monitoring dashboard for UIDAI's regional planning.

---

