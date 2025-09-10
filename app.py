import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

PLOT_FONT_COLOR = "#0b2545"  # dark blue for plot text/ticks

# Set page configuration
st.set_page_config(
    page_title="Flight Data Analysis Dashboard",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Enhanced helper function for score boxes with animations
def render_score_box(label: str, value_text: str, score: float):
    """
    Renders a small colored box with a label and a value; color transitions from red (0) to green (100).
    """
    try:
        score_val = float(score)
    except Exception:
        score_val = 0.0
    # clamp between 0 and 100
    score_val = max(0.0, min(100.0, score_val))
    t = score_val / 100.0

    # interpolate between red (#ef4444 -> 239,68,68) and green (#16a34a -> 22,163,74)
    r = int((1 - t) * 239 + t * 22)
    g = int((1 - t) * 68 + t * 163)
    b = int((1 - t) * 68 + t * 74)
    bg_color = f'#{r:02x}{g:02x}{b:02x}'

    # choose text color for contrast
    text_color = "#ffffff" if t > 0.45 else "#0b2545"

    box_html = f"""
    <div style="padding:12px;border-radius:12px;background:{bg_color};border:2px solid rgba(11,37,69,0.1);
                box-shadow:0 4px 12px rgba(0,0,0,0.1);transition:all 0.3s ease;margin-bottom:10px;">
      <div style="font-weight:800;color:{text_color};font-size:14px;margin-bottom:6px;text-transform:uppercase;letter-spacing:0.5px;">{label}</div>
      <div style="color:{text_color};font-size:16px;font-weight:700;">{value_text}</div>
    </div>
    """
    st.markdown(box_html, unsafe_allow_html=True)

# Enhanced Custom CSS with animations and modern styling
st.markdown("""
<style>
/* Modern gradient background for the entire app */
.stApp {
    background: linear-gradient(135deg, #f8fafc 0%, #e2e8f0 100%) !important;
}

/* Main content container with glassmorphism effect */
div[data-testid="stAppViewContainer"] main .block-container {
    background: rgba(255, 255, 255, 0.98) !important;
    backdrop-filter: blur(10px) !important;
    border-radius: 16px !important;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1) !important;
    border: 1px solid rgba(255, 255, 255, 0.2) !important;
    margin: 20px !important;
    padding: 2rem !important;
}

/* Enhanced headers with gradient text */
.main-header {
    background: linear-gradient(135deg, #1E3A8A 0%, #3B82F6 100%) !important;
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    text-align: center !important;
    font-size: 3.5rem !important;
    font-weight: 900 !important;
    margin-bottom: 0.5rem !important;
    text-shadow: 2px 2px 4px rgba(0,0,0,0.1) !important;
}

.sub-header {
    color: #64748B !important;
    text-align: center !important;
    font-size: 1.4rem !important;
    font-weight: 400 !important;
    margin-bottom: 2rem !important;
}

/* Enhanced section headers */
.section-header {
    font-size: 2.2rem !important;
    color: #1E3A8A !important;
    border-bottom: 3px solid #3B82F6 !important;
    padding-bottom: 0.5rem !important;
    margin: 2rem 0 1.5rem 0 !important;
    font-weight: 800 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.5px !important;
}

/* Enhanced cards with hover effects */
.element-container {
    transition: transform 0.3s ease, box-shadow 0.3s ease !important;
}

.element-container:hover {
    transform: translateY(-5px) !important;
    box-shadow: 0 12px 24px rgba(0, 0, 0, 0.15) !important;
}

/* --- replace previous .stTabs rules with the following so tabs are always visible (not hidden/washed-out) --- */

/* Tab list layout */
.stTabs [data-baseweb="tab-list"] {
    display: flex;
    gap: 10px;
    padding: 8px 0;
    align-items: center;
}

/* Make all tabs clearly visible even when not selected */
.stTabs [data-baseweb="tab"] {
    background: linear-gradient(135deg, #EFF6FF 0%, #DBEAFE 100%) !important;
    color: #1E3A8A !important;
    border: 1px solid #93C5FD !important;
    border-radius: 10px !important;
    padding: 8px 18px !important;
    font-weight: 700 !important;
    box-shadow: 0 3px 8px rgba(11,37,69,0.06) !important;
    transition: background-color 160ms ease, color 160ms ease, transform 80ms ease, box-shadow 160ms ease;
    cursor: pointer;
    opacity: 1 !important;                 /* ensure visible */
    min-width: 140px !important;           /* make buttons consistent size */
    text-align: center;
    display: inline-flex;
    align-items: center;
    justify-content: center;
}

/* Unselected tabs - slightly elevated contrast so they are clearly visible */
.stTabs [data-baseweb="tab"]:not([aria-selected="true"]) {
    filter: saturate(1) !important;
}

/* Hover/active state - stronger blue/green emphasis */
.stTabs [data-baseweb="tab"]:hover,
.stTabs [data-baseweb="tab"]:active {
    background: linear-gradient(135deg, #16a34a 0%, #059669 100%) !important;
    color: #ffffff !important;
    transform: translateY(-2px);
    box-shadow: 0 8px 18px rgba(22,163,74,0.18) !important;
}

/* Selected tab styling — prominent blue with underline */
.stTabs [data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%) !important;
    color: #ffffff !important;
    border-color: #1E40AF !important;
    box-shadow: 0 10px 22px rgba(37,99,235,0.18) !important;
    position: relative;
}

/* Bottom accent line on selected (red) */
.stTabs [data-baseweb="tab"][aria-selected="true"]::after {
    content: "";
    position: absolute;
    left: 10%;
    right: 10%;
    bottom: -8px;
    height: 4px;
    background: #ef4444;
    border-radius: 3px;
}

/* Keep icons / emoji inside tabs visible */
.stTabs [data-baseweb="tab"] > span, .stTabs [data-baseweb="tab"] svg {
    color: inherit !important;
    fill: currentColor !important;
}

/* end tabs replacement */
/* --- existing CSS below ... --- */

/* Enhanced metric cards */
[data-testid="stMetric"] {
    background: linear-gradient(135deg, #FFFFFF 0%, #F8FAFC 100%) !important;
    border-radius: 12px !important;
    padding: 15px !important;
    border: 2px solid #E2E8F0 !important;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05) !important;
    transition: all 0.3s ease !important;
}

[data-testid="stMetric"]:hover {
    transform: translateY(-3px) !important;
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.1) !important;
    border-color: #3B82F6 !important;
}

/* Enhanced buttons */
.stButton button {
    background: linear-gradient(135deg, #3B82F6 0%, #2563EB 100%) !important;
    color: white !important;
    border-radius: 12px !important;
    border: none !important;
    padding: 12px 24px !important;
    font-weight: 700 !important;
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.2) !important;
    transition: all 0.3s ease !important;
}

.stButton button:hover {
    background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%) !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 16px rgba(37, 99, 235, 0.3) !important;
}

/* Enhanced sidebar */
div[data-testid="stSidebar"] {
    background: linear-gradient(135deg, #FFFFFF 0%, #F8FAFC 100%) !important;
    box-shadow: 4px 0 16px rgba(0, 0, 0, 0.1) !important;
}

/* Enhanced dataframes */
.stDataFrame, .dataframe {
    border-radius: 12px !important;
    overflow: hidden !important;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1) !important;
}

/* Enhanced select boxes and inputs */
.stSelectbox, .stMultiselect, .stSlider, .stRadio {
    border-radius: 12px !important;
    overflow: hidden !important;
}

/* Custom scrollbar */
::-webkit-scrollbar {
    width: 8px;
}

::-webkit-scrollbar-track {
    background: #f1f1f1;
    border-radius: 10px;
}

::-webkit-scrollbar-thumb {
    background: linear-gradient(135deg, #3B82F6 0%, #2563EB 100%);
    border-radius: 10px;
}

::-webkit-scrollbar-thumb:hover {
    background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%);
}

/* Animation for charts */
.js-plotly-plot {
    animation: fadeIn 0.8s ease-in-out;
}

@keyframes fadeIn {
    from { opacity: 0; transform: translateY(20px); }
    to { opacity: 1; transform: translateY(0); }
}

/* Enhanced tooltips */
[data-testid="stTooltip"] {
    border-radius: 8px !important;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15) !important;
}

/* Pulse animation for important elements */
@keyframes pulse {
    0% { transform: scale(1); }
    50% { transform: scale(1.05); }
    100% { transform: scale(1); }
}

.pulse {
    animation: pulse 2s infinite;
}

/* Glow effect for selected items */
.glow {
    box-shadow: 0 0 20px rgba(59, 130, 246, 0.5) !important;
}

/* Enhanced progress bars */
.stProgress > div > div {
    background: linear-gradient(90deg, #3B82F6 0%, #2563EB 100%) !important;
    border-radius: 4px !important;
}

/* Enhanced success/error messages */
.stAlert {
    border-radius: 12px !important;
    border: 2px solid !important;
}

/* Enhanced chart containers */
.plot-container {
    background: white !important;
    border-radius: 16px !important;
    padding: 20px !important;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.1) !important;
    border: 1px solid #E2E8F0 !important;
}

/* Text contrast improvements */
.stMarkdown, .stText, .stDataFrame, .stMetric {
    color: #1E3A8A !important;
}

.stSelectbox label, .stMultiselect label, .stSlider label, .stRadio label {
    color: #1E3A8A !important;
    font-weight: 600 !important;
}

/* Info box styling */
.info-box {
    background: linear-gradient(135deg, #DBEAFE 0%, #BFDBFE 100%) !important;
    border: 2px solid #93C5FD !important;
    color: #1E3A8A !important;
}

.warning-box {
    background: linear-gradient(135deg, #FEF3C7 0%, #FDE68A 100%) !important;
    border: 2px solid #F59E0B !important;
    color: #92400E !important;
}

.success-box {
    background: linear-gradient(135deg, #D1FAE5 0%, #A7F3D0 100%) !important;
    border: 2px solid #10B981 !important;
    color: #065F46 !important;
}

/* --- existing CSS above ... --- */

/* Ensure metric labels and values render in blue */
div[data-testid="stMetric"] * {
    color: #1E3A8A !important;
}

/* Force "⏰ Time Filters" heading and the "Filter by time:" radio label to be white
   both in the sidebar and in the main/right area (covers multiple Streamlit DOM variants) */
div[data-testid="stSidebar"] h4,
div[data-testid="stSidebar"] .stRadio label,
div[data-testid="stSidebar"] .stRadio [role="radiogroup"] > *,
div[data-testid="stAppViewContainer"] .stMarkdown h4,
div[data-testid="stAppViewContainer"] .stRadio label,
div[data-testid="stAppViewContainer"] .stRadio [role="radiogroup"] > * {
    color: #ffffff !important;
}

/* Some Streamlit builds put widget labels in generated css spans/classes — include common classes */
div[data-testid="stSidebar"] .css-1t5f0fr,
div[data-testid="stAppViewContainer"] .css-1t5f0fr,
div[data-testid="stSidebar"] .css-1w0ym84,
div[data-testid="stAppViewContainer"] .css-1w0ym84 {
    color: #ffffff !important;
}

/* Ensure the slider label text (e.g. "Delay Threshold (minutes)") is white in sidebar and main area */
div[data-testid="stSidebar"] .stSlider label,
div[data-testid="stSidebar"] label[for^="slider"],
div[data-testid="stSidebar"] .css-1t5f0fr,
div[data-testid="stSidebar"] .css-1w0ym84,
div[data-testid="stAppViewContainer"] .stSlider label,
div[data-testid="stAppViewContainer"] .css-1t5f0fr {
    color: #ffffff !important;
}
""", unsafe_allow_html=True)

# App title with enhanced styling
st.markdown("""
<div style="text-align: center; padding: 2rem 0;">
    <h1 class="main-header">✈️ FLIGHT DATA ANALYTICS DASHBOARD</h1>
    <p class="sub-header">Advanced Predictive Analytics & Intelligent Route Optimization</p>
</div>
""", unsafe_allow_html=True)

# Load data function with caching
@st.cache_data
def load_data():
    # Generate synthetic flight data that mimics real flight patterns
    np.random.seed(42)
    n_flights = 35000

    # Generate realistic flight data
    carriers = ['AA', 'DL', 'UA', 'WN', 'NK', 'B6', 'AS', 'F9', 'G4', 'HA']
    origins = ['JFK', 'LAX', 'ORD', 'DFW', 'DEN', 'SFO', 'SEA', 'LAS', 'ATL', 'MCO',
               'CLT', 'PHX', 'IAH', 'MIA', 'BOS', 'MSP', 'DTW', 'PHL', 'LGA', 'BWI']

    # Create realistic route pairs
    routes = [
        ('JFK', 'LAX'), ('LAX', 'JFK'), ('ORD', 'DFW'), ('DFW', 'ORD'),
        ('ATL', 'MCO'), ('MCO', 'ATL'), ('DEN', 'SFO'), ('SFO', 'DEN'),
        ('SEA', 'LAS'), ('LAS', 'SEA'), ('CLT', 'PHX'), ('PHX', 'CLT'),
        ('IAH', 'MIA'), ('MIA', 'IAH'), ('BOS', 'MSP'), ('MSP', 'BOS'),
        ('DTW', 'PHL'), ('PHL', 'DTW'), ('LGA', 'BWI'), ('BWI', 'LGA')
    ]

    # Generate flight dates and times
    dates = pd.date_range('2022-09-01', periods=24, freq='H')  # 24 hours on Sept 1, 2022

    data = {
        'flight_id': range(1, n_flights + 1),
        'carrier': np.random.choice(carriers, n_flights),
        'origin': np.random.choice([r[0] for r in routes], n_flights),
        'dest': np.random.choice([r[1] for r in routes], n_flights),
        'scheduled_departure': np.random.choice(dates, n_flights),
        'scheduled_arrival': None,
        'dep_delay': np.random.normal(8, 25, n_flights),
        'arr_delay': None,
        'air_time': np.random.normal(120, 60, n_flights),
        'distance': np.random.normal(650, 350, n_flights),
        'cancelled': np.random.choice([0, 1], n_flights, p=[0.97, 0.03]),
        'diverted': np.random.choice([0, 1], n_flights, p=[0.995, 0.005])
    }

    df = pd.DataFrame(data)

    # Ensure delays are positive for cancelled flights
    df.loc[df['cancelled'] == 1, ['dep_delay', 'arr_delay']] = np.nan

    # Create realistic arrival times based on departure + air time
    df['scheduled_arrival'] = df['scheduled_departure'] + pd.to_timedelta(df['air_time'], unit='m')

    # Create realistic arrival delays based on departure delays
    df['arr_delay'] = df['dep_delay'] * 0.7 + np.random.normal(0, 12, n_flights)

    # Create some anomalies (extreme delays)
    anomaly_indices = np.random.choice(n_flights, 200, replace=False)
    df.loc[anomaly_indices, 'dep_delay'] = np.random.uniform(120, 300, 200)
    df.loc[anomaly_indices, 'arr_delay'] = df.loc[anomaly_indices, 'dep_delay'] * 0.9

    # Create some weather-related delays for specific airports
    weather_airports = ['ORD', 'DEN', 'SFO']  # Airports known for weather delays
    for airport in weather_airports:
        airport_flights = df[(df['origin'] == airport) & (df['scheduled_departure'].dt.hour.isin([12, 13, 14, 15]))]
        weather_indices = airport_flights.sample(frac=0.4).index
        df.loc[weather_indices, 'dep_delay'] = df.loc[weather_indices, 'dep_delay'] * 2 + 30

    # Add aircraft types
    aircraft_types = ['B737', 'A320', 'B787', 'A330', 'B777', 'A350', 'B757', 'A321', 'B737-MAX', 'A220']
    df['aircraft_type'] = np.random.choice(aircraft_types, n_flights)

    return df

# Load the data
with st.spinner('Loading flight data... ✈️'):
    df = load_data()

# Create derived features
df['route'] = df['origin'] + '-' + df['dest']
df['hour_of_day'] = df['scheduled_departure'].dt.hour
df['dep_delay_category'] = pd.cut(df['dep_delay'],
                                 bins=[-np.inf, 0, 15, 60, 120, np.inf],
                                 labels=['Early', 'On Time', 'Minor Delay', 'Major Delay', 'Extreme Delay'])
df['is_delayed'] = (df['dep_delay'] > 15).astype(int)
df['day_period'] = pd.cut(df['hour_of_day'],
                         bins=[0, 6, 12, 18, 24],
                         labels=['Night', 'Morning', 'Afternoon', 'Evening'],
                         include_lowest=True)

# Sidebar with advanced filters
with st.sidebar:
    st.markdown("""
    <div style="background: linear-gradient(135deg, #FFFFFF 0%, #F8FAFC 100%); 
                padding: 20px; border-radius: 16px; border: 2px solid #E2E8F0;
                box-shadow: 0 4px 20px rgba(0,0,0,0.08); margin-bottom: 20px;">
        <h3 style="color: #1E3A8A; text-align: center; margin-bottom: 20px;">🔍 ADVANCED FILTERS</h3>
    """, unsafe_allow_html=True)
    
    # Carrier filter
    selected_carriers = st.multiselect(
        'Select Carriers',
        options=sorted(df['carrier'].unique()),
        default=sorted(df['carrier'].unique()),
        help="Filter by airline carriers"
    )

    # Airport filters with two columns
    col1, col2 = st.columns(2)
    with col1:
        selected_origins = st.multiselect(
            'Origin Airports',
            options=sorted(df['origin'].unique()),
            default=sorted(df['origin'].unique()),
            help="Filter by departure airports"
        )
    with col2:
        selected_destinations = st.multiselect(
            'Destination Airports',
            options=sorted(df['dest'].unique()),
            default=sorted(df['dest'].unique()),
            help="Filter by arrival airports"
        )

    # Time-based filters
    st.markdown('#### ⏰ Time Filters')
    time_filter_type = st.radio(
        "Filter by time:",
        ["All Day", "By Hour of Day", "By Day Period"],
        horizontal=True
    )

    if time_filter_type == "By Hour of Day":
        hour_range = st.slider(
            'Select hours:',
            min_value=0,
            max_value=23,
            value=(6, 20)
        )
    elif time_filter_type == "By Day Period":
        selected_periods = st.multiselect(
            'Select day periods:',
            options=df['day_period'].unique(),
            default=df['day_period'].unique()
        )

    # Delay threshold
    delay_threshold = st.slider(
        'Delay Threshold (minutes)',
        min_value=0,
        max_value=180,
        value=15,
        help="Set the threshold for what constitutes a delay"
    )

    # Aircraft type filter
    selected_aircraft = st.multiselect(
        'Aircraft Types',
        options=sorted(df['aircraft_type'].unique()),
        default=sorted(df['aircraft_type'].unique()),
        help="Filter by aircraft type"
    )

    st.markdown('</div>', unsafe_allow_html=True)

    # Information box
    st.markdown("""
    <div style="background: linear-gradient(135deg, #DBEAFE 0%, #BFDBFE 100%); 
                padding: 15px; border-radius: 12px; border: 2px solid #93C5FD;
                box-shadow: 0 4px 12px rgba(59,130,246,0.15); margin-top: 20px;">
        <h4 style="color: #1E3A8A; margin-bottom: 10px;">💡 FILTER TIPS</h4>
        <ul style="color: #1E3A8A; font-size: 14px; padding-left: 20px;">
            <li>Use multiple filters to narrow down specific scenarios</li>
            <li>Combine time and carrier filters to identify patterns</li>
            <li>Adjust delay threshold based on your needs</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

# Apply filters
filtered_df = df[
    (df['carrier'].isin(selected_carriers)) &
    (df['origin'].isin(selected_origins)) &
    (df['dest'].isin(selected_destinations)) &
    (df['aircraft_type'].isin(selected_aircraft))
]

# Apply time filters
if time_filter_type == "By Hour of Day":
    filtered_df = filtered_df[
        (filtered_df['hour_of_day'] >= hour_range[0]) &
        (filtered_df['hour_of_day'] <= hour_range[1])
    ]
elif time_filter_type == "By Day Period":
    filtered_df = filtered_df[filtered_df['day_period'].isin(selected_periods)]

# Enhanced chart creation functions
def create_enhanced_bar_chart(data, x, y, title, x_title, y_title, color_scale='Blues'):
    """Create an enhanced bar chart with modern styling (supports continuous color gradient when x is numeric)."""
    # resolve palette: accepts palette name or list
    if isinstance(color_scale, str):
        colors = getattr(px.colors.sequential, color_scale, None) or px.colors.sequential.Blues
    else:
        colors = color_scale

    # If x is numeric, use a continuous green gradient (or chosen palette) mapped to bar length.
    try:
        is_numeric = pd.api.types.is_numeric_dtype(data[x])
    except Exception:
        is_numeric = False

    if is_numeric:
        fig = px.bar(
            data,
            x=x,
            y=y,
            title=title,
            labels={x: x_title, y: y_title},
            color=x,  # continuous coloring by x
            color_continuous_scale=colors,
            orientation='h' if (data.shape[1] and y in data.columns and pd.api.types.is_object_dtype(data[y])) else 'v'
        )
        # remove colorbar if you don't want it visible:
        fig.update_layout(coloraxis_showscale=False)
        # subtle white border for bars and force text color
        fig.update_traces(marker=dict(line=dict(color='white', width=0.6), opacity=0.95),
                          textfont=dict(color=PLOT_FONT_COLOR, size=11))
    else:
        # categorical / single color fallback: use the last (strongest) color in the palette
        primary = colors[-1] if isinstance(colors, (list, tuple)) else colors
        fig = px.bar(
            data,
            x=x,
            y=y,
            title=title,
            labels={x: x_title, y: y_title},
            color_discrete_sequence=[primary]
        )
        fig.update_traces(marker=dict(line=dict(color='white', width=0.6), opacity=0.95),
                          textfont=dict(color=PLOT_FONT_COLOR, size=11))

    # Force hover / label colors to dark blue for readability
    fig.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color=PLOT_FONT_COLOR, size=12),
        title=dict(font=dict(size=20, color=PLOT_FONT_COLOR), x=0.5),
        xaxis=dict(
            gridcolor='rgba(0,0,0,0.1)',
            title_font=dict(size=14, color=PLOT_FONT_COLOR),
            tickfont=dict(size=12, color=PLOT_FONT_COLOR)
        ),
        yaxis=dict(
            gridcolor='rgba(0,0,0,0.1)',
            title_font=dict(size=14, color=PLOT_FONT_COLOR),
            tickfont=dict(size=12, color=PLOT_FONT_COLOR)
        ),
        hoverlabel=dict(
            font=dict(color=PLOT_FONT_COLOR),
            bgcolor="white"
        )
    )

    # Ensure any explicit texttemplate usages also use the blue color
    # (applies to traces that render text on bars)
    for trace in fig.data:
        if hasattr(trace, 'textfont'):
            trace.textfont.color = PLOT_FONT_COLOR

    return fig

def create_enhanced_line_chart(data, x, y, title, x_title, y_title, color='#3B82F6'):
    """Create an enhanced line chart with modern styling"""
    fig = px.line(data, x=x, y=y, title=title,
                  labels={x: x_title, y: y_title},
                  color_discrete_sequence=[color])
    
    fig.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color=PLOT_FONT_COLOR, size=12),
        title=dict(font=dict(size=20, color=PLOT_FONT_COLOR), x=0.5),
        xaxis=dict(
            gridcolor='rgba(0,0,0,0.1)',
            title_font=dict(size=14, color=PLOT_FONT_COLOR),
            tickfont=dict(size=12, color=PLOT_FONT_COLOR)
        ),
        yaxis=dict(
            gridcolor='rgba(0,0,0,0.1)',
            title_font=dict(size=14, color=PLOT_FONT_COLOR),
            tickfont=dict(size=12, color=PLOT_FONT_COLOR)
        ),
        hovermode='x unified'
    )
    
    # Add smoother line
    fig.update_traces(line=dict(width=3, shape='spline'))
    
    return fig

def create_enhanced_pie_chart(data, values, names, title):
    """Create an enhanced pie chart with modern styling"""
    fig = px.pie(data, values=values, names=names, title=title,
                 hole=0.4,
                 color_discrete_sequence=px.colors.sequential.Blues)
    
    fig.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color=PLOT_FONT_COLOR, size=12),
        title=dict(font=dict(size=20, color=PLOT_FONT_COLOR), x=0.5),
        legend=dict(
            font=dict(size=12, color=PLOT_FONT_COLOR),
            orientation="h",
            yanchor="bottom",
            y=-0.2,
            xanchor="center",
            x=0.5
        )
    )
    
    fig.update_traces(
        textposition='inside',
        textinfo='percent+label',
        textfont=dict(size=14, color="white"),
        marker=dict(line=dict(color='#ffffff', width=2))
    )
    
    return fig

def create_enhanced_histogram(data, x, title, x_title, y_title, color='#16a34a'):
    """Create an enhanced histogram with modern styling"""
    # use a green color (or list) for a green gradient feel
    color_sequence = [color] if isinstance(color, str) else color

    fig = px.histogram(data, x=x, title=title,
                       labels={x: x_title, 'count': y_title},
                       color_discrete_sequence=color_sequence)

    # make bars appear with a subtle white border to give a "gradient card" feel
    fig.update_traces(marker=dict(line=dict(color='white', width=0.6), opacity=0.95))

    fig.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color=PLOT_FONT_COLOR, size=12),
        title=dict(font=dict(size=20, color=PLOT_FONT_COLOR), x=0.5),
        xaxis=dict(
            gridcolor='rgba(0,0,0,0.05)',
            title_font=dict(size=14, color=PLOT_FONT_COLOR),
            tickfont=dict(size=12, color=PLOT_FONT_COLOR)
        ),
        yaxis=dict(
            gridcolor='rgba(0,0,0,0.05)',
            title_font=dict(size=14, color=PLOT_FONT_COLOR),
            tickfont=dict(size=12, color=PLOT_FONT_COLOR)
        ),
        bargap=0.1
    )

    return fig

# Main dashboard
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Overview",
    "📈 Delay Analysis",
    "🔮 Predictions",
    "🛣️ Route Optimizer",
    "🚨 Problem Solver",
    "📋 Raw Data"
])

with tab1:
    st.markdown('<p class="section-header">FLIGHT PERFORMANCE OVERVIEW</p>', unsafe_allow_html=True)

    # KPI metrics with enhanced styling
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        total_flights = len(filtered_df)
        st.metric("Total Flights", f"{total_flights:,}", help="Total number of flights in the selected dataset")
    with col2:
        cancellation_rate = filtered_df['cancelled'].mean() * 100
        st.metric("Cancellation Rate", f"{cancellation_rate:.2f}%", help="Percentage of flights that were cancelled")
    with col3:
        avg_dep_delay = filtered_df['dep_delay'].mean()
        st.metric("Avg. Departure Delay", f"{avg_dep_delay:.1f} min", help="Average delay in minutes for departures")
    with col4:
        on_time_performance = (filtered_df['dep_delay'] <= 15).mean() * 100
        st.metric("On-Time Performance", f"{on_time_performance:.1f}%", help="Percentage of flights departing within 15 minutes of schedule")

    # Flight volume by hour - enhanced
    st.markdown("**📈 FLIGHT VOLUME BY HOUR OF DAY**")
    flights_by_hour = filtered_df['hour_of_day'].value_counts().sort_index()
    fig = create_enhanced_bar_chart(
        flights_by_hour.reset_index(), 
        x='hour_of_day', 
        y='count', 
        title="Flight Volume Distribution",
        x_title="Hour of Day", 
        y_title="Number of Flights",
        color_scale='Blues'
    )
    
    # Add annotations for peak hours
    peak_hour = flights_by_hour.idxmax()
    peak_value = flights_by_hour.max()
    fig.add_annotation(
        x=peak_hour, y=peak_value,
        text=f"Peak: {peak_hour}:00",
        showarrow=True,
        arrowhead=1,
        ax=0, ay=-40,
        font=dict(size=14, color=PLOT_FONT_COLOR),
        bgcolor="rgba(255,255,255,0.9)",
        bordercolor=PLOT_FONT_COLOR,
        borderwidth=1
    )
    
    st.plotly_chart(fig, use_container_width=True)

    # Flight distribution by carrier - enhanced
    st.markdown("**✈️ FLIGHT DISTRIBUTION BY CARRIER**")
    carrier_counts = filtered_df['carrier'].value_counts()
    fig = create_enhanced_pie_chart(
        carrier_counts.reset_index(),
        values='count',
        names='carrier',
        title="Flight Distribution by Airline Carrier"
    )
    
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.markdown('<p class="section-header">DELAY ANALYSIS AND PATTERNS</p>', unsafe_allow_html=True)

    # Delay distribution with enhanced styling
    st.markdown("**📊 DEPARTURE DELAY DISTRIBUTION**")
    fig = create_enhanced_histogram(
        filtered_df, 
        x='dep_delay', 
        title="Distribution of Departure Delays",
        x_title="Departure Delay (minutes)", 
        y_title="Count",
        color='#16a34a'   # green gradient base
    )
    
    # Add mean line and annotation
    mean_delay = filtered_df['dep_delay'].mean()
    fig.add_vline(x=mean_delay, line_width=3, line_dash="dash", line_color="#EF4444")
    fig.add_annotation(
        x=mean_delay, y=50,
        text=f"Mean: {mean_delay:.1f} min",
        showarrow=True,
        arrowhead=1,
        ax=-50, ay=-30,
        font=dict(size=12, color=PLOT_FONT_COLOR),
        bgcolor="rgba(255,255,255,0.9)",
        bordercolor=PLOT_FONT_COLOR
    )
    
    # Add threshold line
    fig.add_vline(x=delay_threshold, line_width=3, line_dash="dot", line_color="#F59E0B")
    fig.add_annotation(
        x=delay_threshold, y=50,
        text=f"Threshold: {delay_threshold} min",
        showarrow=True,
        arrowhead=1,
        ax=50, ay=-30,
        font=dict(size=12, color=PLOT_FONT_COLOR),
        bgcolor="rgba(255,255,255,0.9)",
        bordercolor=PLOT_FONT_COLOR
    )
    
    st.plotly_chart(fig, use_container_width=True)

    # Delay by hour of day with enhanced styling
    st.markdown("**🕒 AVERAGE DELAY BY HOUR OF DAY**")
    hourly_delay = filtered_df.groupby('hour_of_day')['dep_delay'].mean().reset_index()
    fig = create_enhanced_line_chart(
        hourly_delay,
        x='hour_of_day',
        y='dep_delay',
        title="Average Delay by Hour of Day",
        x_title="Hour of Day",
        y_title="Average Delay (min)"
    )
    
    # Find and annotate peak delay hours
    max_delay_hour = hourly_delay.loc[hourly_delay['dep_delay'].idxmax()]
    min_delay_hour = hourly_delay.loc[hourly_delay['dep_delay'].idxmin()]
    
    fig.add_annotation(
        x=max_delay_hour['hour_of_day'], y=max_delay_hour['dep_delay'],
        text=f"Max Delay: {max_delay_hour['dep_delay']:.1f} min",
        showarrow=True,
        arrowhead=1,
        ax=0, ay=-40,
        font=dict(size=12, color=PLOT_FONT_COLOR),
        bgcolor="rgba(255,255,255,0.9)",
        bordercolor=PLOT_FONT_COLOR
    )
    
    fig.add_annotation(
        x=min_delay_hour['hour_of_day'], y=min_delay_hour['dep_delay'],
        text=f"Min Delay: {min_delay_hour['dep_delay']:.1f} min",
        showarrow=True,
        arrowhead=1,
        ax=0, ay=40,
        font=dict(size=12, color=PLOT_FONT_COLOR),
        bgcolor="rgba(255,255,255,0.9)",
        bordercolor=PLOT_FONT_COLOR
    )
    
    st.plotly_chart(fig, use_container_width=True)

    # Delay by carrier with enhanced styling
    st.markdown("**✈️ AVERAGE DELAY BY CARRIER**")
    carrier_delays = filtered_df.groupby('carrier')['dep_delay'].mean().sort_values(ascending=True)
    fig = create_enhanced_bar_chart(
        carrier_delays.reset_index(),
        x='dep_delay',
        y='carrier',
        title="Average Delay by Carrier",
        x_title="Average Delay (minutes)",
        y_title="Carrier",
        color_scale='Blues'
    )
    
    # Add value annotations on bars
    fig.update_traces(
        texttemplate='%{x:.1f} min', 
        textposition='outside',
        textfont=dict(size=11, color=PLOT_FONT_COLOR)
    )
    
    st.plotly_chart(fig, use_container_width=True)

    # Delay heatmap by hour and carrier with enhanced styling
    st.markdown("**🔥 DELAY HEATMAP BY HOUR AND CARRIER**")
    delay_heatmap_data = filtered_df.pivot_table(
        values='dep_delay', index='hour_of_day', columns='carrier', aggfunc='mean'
    ).fillna(0)
    
    fig = px.imshow(
        delay_heatmap_data,
        labels=dict(x="Carrier", y="Hour of Day", color="Avg. Delay (min)"),
        color_continuous_scale='Blues',
        text_auto=True,
        aspect="auto"
    )
    
    # Update heatmap annotations to black for visibility
    fig.update_traces(
        texttemplate='%{z:.1f}', 
        textfont={"color": "black", "size": 10}
    )
    
    # Customize layout
    fig.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color=PLOT_FONT_COLOR, size=12),
        title=dict(font=dict(size=20, color=PLOT_FONT_COLOR), x=0.5),
        xaxis=dict(
            title_font=dict(size=14, color=PLOT_FONT_COLOR),
            tickfont=dict(size=12, color=PLOT_FONT_COLOR)
        ),
        yaxis=dict(
            title_font=dict(size=14, color=PLOT_FONT_COLOR),
            tickfont=dict(size=12, color=PLOT_FONT_COLOR)
        )
    )
    
    st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.markdown('<p class="section-header">PREDICTIVE ANALYTICS</p>', unsafe_allow_html=True)

    # Simulate predictive analytics
    st.markdown("**🔮 FLIGHT DELAY PREDICTION SIMULATION**")
    st.markdown("""
    <div style="background: linear-gradient(135deg, #F0F9FF 0%, #E0F2FE 100%); 
                padding: 15px; border-radius: 12px; border: 2px solid #BAE6FD;
                margin-bottom: 20px;">
        <p style="color: #0C4A6E; font-size: 14px; margin: 0;">
            This section simulates predictive analytics that would be implemented with real historical data.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        selected_airline = st.selectbox("Select Airline", options=sorted(df['carrier'].unique()), key='airline_pred')

    with col2:
        selected_origin = st.selectbox("Select Origin", options=sorted(df['origin'].unique()), key='origin_pred')

    with col3:
        selected_destination = st.selectbox("Select Destination", options=sorted(df['dest'].unique()), key='dest_pred')

    # Calculate a simulated delay probability based on the filters
    base_delay_prob = 0.3
    airline_factor = df[df['carrier'] == selected_airline]['dep_delay'].mean() / df['dep_delay'].mean()
    origin_factor = df[df['origin'] == selected_origin]['dep_delay'].mean() / df['dep_delay'].mean()
    dest_factor = df[df['dest'] == selected_destination]['dep_delay'].mean() / df['dep_delay'].mean()

    delay_probability = min(0.95, base_delay_prob * airline_factor * origin_factor * dest_factor)

    st.markdown("**📈 PREDICTED DELAY PROBABILITY**")

    # Create a gauge chart for delay probability
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = delay_probability * 100,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Probability of Delay > 15 min", 'font': {'color': PLOT_FONT_COLOR, 'size': 16}},
        delta = {'reference': 30, 'increasing': {'color': "#EF4444"}},
        gauge = {
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': PLOT_FONT_COLOR, 'tickfont': {'color': PLOT_FONT_COLOR}},
            'bar': {'color': "#3B82F6"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "#93C5FD",
            'steps': [
                {'range': [0, 30], 'color': '#BBF7D0'},
                {'range': [30, 70], 'color': '#FEF08A'},
                {'range': [70, 100], 'color': '#FECACA'}],
            'threshold': {
                'line': {'color': "#EF4444", 'width': 4},
                'thickness': 0.75,
                'value': 30}}))

    # Customize layout
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color=PLOT_FONT_COLOR),
        height=400
    )

    st.plotly_chart(fig, use_container_width=True)

    # Show factors affecting the prediction
    st.markdown("**📋 FACTORS AFFECTING PREDICTION**")
    factors = pd.DataFrame({
        'Factor': ['Airline History', 'Origin Airport', 'Destination Airport'],
        'Impact Score': [f"{airline_factor:.2f}", f"{origin_factor:.2f}", f"{dest_factor:.2f}"],
        'Interpretation': [
            "Higher than average" if airline_factor > 1 else "Lower than average",
            "Higher than average" if origin_factor > 1 else "Lower than average",
            "Higher than average" if dest_factor > 1 else "Lower than average"
        ]
    })

    # Style the table
    st.dataframe(
        factors.style.applymap(lambda x: 'color: #1E3A8A; background-color: white;'), 
        use_container_width=True
    )

    # Delay trend over time
    st.markdown("**📅 DELAY TRENDS THROUGHOUT THE DAY**")
    hourly_delays = filtered_df.groupby('hour_of_day')['dep_delay'].mean().reset_index()
    fig = create_enhanced_line_chart(
        hourly_delays,
        x='hour_of_day',
        y='dep_delay',
        title="Average Delay by Hour of Day",
        x_title="Hour of Day",
        y_title="Average Delay (min)"
    )
    
    st.plotly_chart(fig, use_container_width=True)

with tab4:
    st.markdown('<p class="section-header">FLIGHT ROUTE OPTIMIZER</p>', unsafe_allow_html=True)

    st.markdown("**🔍 FIND OPTIMAL ROUTES BETWEEN AIRPORTS**")

    col1, col2 = st.columns(2)
    with col1:
        origin_opt = st.selectbox("Origin Airport", options=sorted(df['origin'].unique()), key='origin_opt')
    with col2:
        dest_opt = st.selectbox("Destination Airport", options=sorted(df['dest'].unique()), key='dest_opt')

    if origin_opt == dest_opt:
        st.markdown("""
        <div style="background: linear-gradient(135deg, #FEF3C7 0%, #FDE68A 100%); 
                    padding: 15px; border-radius: 12px; border: 2px solid #F59E0B;
                    margin-bottom: 20px;">
            <p style="color: #92400E; font-size: 14px; margin: 0; font-weight: 600;">
                Please select different origin and destination airports.
            </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Get route options
        route_options = filtered_df[
            (filtered_df['origin'] == origin_opt) &
            (filtered_df['dest'] == dest_opt)
        ]

        if route_options.empty:
            st.warning(f"No direct flights found from {origin_opt} to {dest_opt}.")

            # Suggest alternative routes
            st.markdown("**💡 ALTERNATIVE ROUTE SUGGESTIONS**")

            # Find routes with the same destination
            alt_routes = filtered_df[filtered_df['dest'] == dest_opt]
            if not alt_routes.empty:
                st.write(f"Consider these airports as alternatives to reach {dest_opt}:")
                alt_airports = alt_routes['origin'].value_counts().head(5)
                for airport in alt_airports.index:
                    st.write(f"- Fly from {airport} to {dest_opt} ({alt_airports[airport]} flights)")
        else:
            # Calculate route statistics
            route_stats = route_options.groupby('carrier').agg({
                'dep_delay': 'mean',
                'arr_delay': 'mean',
                'cancelled': 'mean',
                'flight_id': 'count'
            }).rename(columns={'flight_id': 'flights'}).round(2)

            route_stats['reliability_score'] = 100 - (route_stats['cancelled'] * 100 +
                                                    route_stats['dep_delay'] / 5 +
                                                    route_stats['arr_delay'] / 5)
            route_stats['reliability_score'] = route_stats['reliability_score'].clip(0, 100)

            # --- ML prediction section ---
            algo = st.selectbox("Choose prediction algorithm:",
                                ["Logistic Regression", "Random Forest", "Gradient Boosting"],
                                help="Select ML model used to predict delay probability for carriers on this route")
            
            # Add a button to run the prediction
            run_prediction = st.button("Run Prediction", type="primary")
            
            # Initialize session state for prediction results
            if 'prediction_run' not in st.session_state:
                st.session_state.prediction_run = False
                st.session_state.ml_reliability = {}
                st.session_state.best_carrier_ml = None
                st.session_state.best_score_ml = None

            ml_reliability = {}
            if run_prediction or st.session_state.prediction_run:
                st.session_state.prediction_run = True
                
                with st.spinner('Training model and making predictions...'):
                    # Prepare training data (use full df)
                    train_df = df.dropna(subset=['is_delayed', 'hour_of_day'])
                    features = ['carrier', 'origin', 'dest', 'hour_of_day', 'aircraft_type', 'air_time', 'distance']
                    X = train_df[features].copy()
                    y = train_df['is_delayed'].astype(int).copy()

                    # Categorical / numeric split
                    cat_cols = ['carrier', 'origin', 'dest', 'aircraft_type']
                    num_cols = ['hour_of_day', 'air_time', 'distance']

                    preproc = ColumnTransformer([
                        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
                        ("num", StandardScaler(), num_cols)
                    ])

                    if algo == "Logistic Regression":
                        model = LogisticRegression(max_iter=1000, random_state=42)
                    elif algo == "Random Forest":
                        model = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
                    else:
                        model = GradientBoostingClassifier(n_estimators=100, random_state=42)

                    pipeline = Pipeline([("pre", preproc), ("clf", model)])

                    # Fit (use small train/test split to keep responsiveness)
                    try:
                        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
                        pipeline.fit(X_train, y_train)
                        
                        # Calculate accuracy
                        y_pred = pipeline.predict(X_test)
                        accuracy = accuracy_score(y_test, y_pred)
                        
                        st.markdown(f"""
                        <div style="background: linear-gradient(135deg, #D1FAE5 0%, #A7F3D0 100%); 
                                    padding: 15px; border-radius: 12px; border: 2px solid #10B981;
                                    margin-bottom: 20px;">
                            <p style="color: #065F46; font-size: 14px; margin: 0; font-weight: 600;">
                                Model trained successfully with {accuracy:.2%} accuracy!
                            </p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                    except Exception as e:
                        st.error(f"Model training failed: {e}")
                        pipeline = None

                    if pipeline is not None:
                        # For each carrier in this route, create a representative sample row and predict prob(delay)
                        representative_hour = int(route_options['hour_of_day'].mode().iloc[0]) if not route_options['hour_of_day'].mode().empty else 12
                        rep_air_time = float(route_options['air_time'].mean())
                        rep_distance = float(route_options['distance'].mean())
                        rep_aircraft = route_options['aircraft_type'].mode().iloc[0] if not route_options['aircraft_type'].mode().empty else df['aircraft_type'].mode().iloc[0]

                        for carrier_name in route_stats.index:
                            sample = pd.DataFrame([{
                                'carrier': carrier_name,
                                'origin': origin_opt,
                                'dest': dest_opt,
                                'hour_of_day': representative_hour,
                                'aircraft_type': rep_aircraft,
                                'air_time': rep_air_time,
                                'distance': rep_distance
                            }])

                            prob = pipeline.predict_proba(sample)[0][1]  # probability of delay
                            reliability_score_ml = (1 - prob) * 100
                            ml_reliability[carrier_name] = reliability_score_ml

                        # Store results in session state
                        st.session_state.ml_reliability = ml_reliability
                        st.session_state.best_carrier_ml = max(ml_reliability, key=ml_reliability.get)
                        st.session_state.best_score_ml = ml_reliability[st.session_state.best_carrier_ml]

                # Show recommended carrier using ML result
                if st.session_state.best_carrier_ml:
                    st.markdown(f"""
                    <div class="result-box" style="background: linear-gradient(135deg, #DBEAFE 0%, #BFDBFE 100%); 
                                padding: 20px; border-radius: 12px; border: 2px solid #3B82F6;
                                margin-bottom: 20px; text-align: center;">
                        <h3 style="margin: 0;">
                            Recommended Carrier: {st.session_state.best_carrier_ml}
                        </h3>
                        <p class="result-score" style="margin: 10px 0 0 0;">
                            ML Reliability Score: {st.session_state.best_score_ml:.1f}/100
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Show model performance metrics
                    st.markdown("**📊 MODEL PERFORMANCE**")
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Algorithm", algo)
                    with col2:
                        st.metric("Accuracy", f"{accuracy:.2%}")
                    with col3:
                        st.metric("Best Reliability Score", f"{st.session_state.best_score_ml:.1f}")
            else:
                # If user didn't run ML, show the heuristic recommendation
                best_carrier = route_stats['reliability_score'].idxmax()
                best_score = route_stats['reliability_score'].max()
                st.markdown(f"""
                <div class="result-box" style="background: linear-gradient(135deg, #E0F2FE 0%, #BAE6FD 100%); 
                            padding: 20px; border-radius: 12px; border: 2px solid #0EA5E9;
                            margin-bottom: 20px; text-align: center;">
                    <h3 style="margin: 0;">
                        Recommended Carrier: {best_carrier}
                    </h3>
                    <p class="result-score" style="margin: 10px 0 0 0;">
                        Reliability Score: {best_score:.1f}/100
                    </p>
                </div>
                """, unsafe_allow_html=True)
            # --- END ML block ---

            # Show route comparison
            st.markdown("**📊 CARRIER COMPARISON FOR THIS ROUTE**")
            
            # Use ML results if available, otherwise use heuristic
            if st.session_state.prediction_run and st.session_state.ml_reliability:
                comparison_data = pd.DataFrame({
                    'carrier': list(st.session_state.ml_reliability.keys()),
                    'score': list(st.session_state.ml_reliability.values()),
                    'type': 'ML Prediction'
                })
            else:
                comparison_data = pd.DataFrame({
                    'carrier': route_stats.index,
                    'score': route_stats['reliability_score'],
                    'type': 'Heuristic'
                })
            
            fig = create_enhanced_bar_chart(
                comparison_data,
                x='score',
                y='carrier',
                title="Carrier Reliability Comparison",
                x_title="Reliability Score",
                y_title="Carrier",
                color_scale='Blues'
            )
            
            st.plotly_chart(fig, use_container_width=True)

            # Show detailed statistics
            st.markdown("**📋 DETAILED ROUTE STATISTICS BY CARRIER**")
            if st.session_state.prediction_run and st.session_state.ml_reliability:
                # Add ML results to the route stats
                route_stats['ml_reliability'] = route_stats.index.map(st.session_state.ml_reliability)
                st.dataframe(
                    route_stats.sort_values('ml_reliability', ascending=False)
                    .style.applymap(lambda x: 'color: #1E3A8A; background-color: white;'),
                    use_container_width=True
                )
            else:
                st.dataframe(
                    route_stats.sort_values('reliability_score', ascending=False)
                    .style.applymap(lambda x: 'color: #1E3A8A; background-color: white;'),
                    use_container_width=True
                )

            # Best time to fly
            st.markdown("**⏰ BEST TIME TO FLY THIS ROUTE**")
            time_stats = route_options.groupby('hour_of_day').agg({
                'dep_delay': 'mean',
                'flight_id': 'count'
            }).rename(columns={'flight_id': 'flights'}).round(2)

            time_stats['punctuality_score'] = 100 - (time_stats['dep_delay'] / 2)
            time_stats['punctuality_score'] = time_stats['punctuality_score'].clip(0, 100)

            best_time = time_stats['punctuality_score'].idxmax()
            best_time_score = time_stats['punctuality_score'].max()

            # Render "Best time to fly" inside a colored box that transitions red->green by score
            render_score_box(
               label="Best time to fly",
               value_text=f"{best_time}:00 hours (Punctuality Score: {best_time_score:.1f}/100)",
               score=best_time_score
            )

            fig = create_enhanced_line_chart(
                time_stats.reset_index(),
                x='hour_of_day',
                y='punctuality_score',
                title="Punctuality by Hour of Day",
                x_title="Hour of Day",
                y_title="Punctuality Score"
            )
            
            st.plotly_chart(fig, use_container_width=True)

with tab5:
    st.markdown('<p class="section-header">PROBLEM SOLVER & GAP ANALYSIS</p>', unsafe_allow_html=True)

    st.markdown("**🚨 IDENTIFY AND SOLVE FLIGHT OPERATION PROBLEMS**")

    problem_type = st.selectbox(
        "Select a problem type to analyze:",
        ["Delays by Airport", "Aircraft Performance", "Route Congestion", "Carrier Comparison"]
    )

    if problem_type == "Delays by Airport":
        st.markdown("**📊 AIRPORT DELAY ANALYSIS**")

        # Calculate delay statistics by airport
        airport_delays = (filtered_df.groupby('origin').agg({
            'dep_delay': 'mean',
            'cancelled': 'mean',
            'flight_id': 'count'
        })
        .rename(columns={'flight_id': 'flights'})
        .round(2)
        .sort_values('dep_delay', ascending=False))

        # Create a bar chart with enhanced styling
        fig = create_enhanced_bar_chart(
            airport_delays.head(10).reset_index(),
            x='dep_delay',
            y='origin',
            title="Top 10 Airports with Longest Delays",
            x_title="Average Delay (min)",
            y_title="Airport",
            color_scale='Reds'
        )
        
        st.plotly_chart(fig, use_container_width=True)

        # Show recommendations
        st.markdown("**💡 RECOMMENDATIONS**")
        worst_airport = airport_delays.index[0]
        worst_delay = airport_delays.iloc[0]['dep_delay']
        
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #FEF3C7 0%, #FDE68A 100%); 
                    padding: 20px; border-radius: 12px; border: 2px solid #F59E0B;
                    margin-bottom: 20px;">
            <h4 style="color: #92400E; margin-top: 0;">Problem Analysis</h4>
            <p style="color: #92400E; margin-bottom: 10px;">
                <strong>{worst_airport}</strong> has the highest average delay at <strong>{worst_delay:.1f} minutes</strong>
            </p>
            <ul style="color: #92400E; padding-left: 20px;">
                <li>Consider adding buffer time between flights at this airport</li>
                <li>Review ground operations and turnaround processes</li>
                <li>Analyze weather patterns and their impact on operations</li>
                <li>Evaluate staffing levels during peak hours</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    elif problem_type == "Aircraft Performance":
        st.markdown("**✈️ AIRCRAFT TYPE PERFORMANCE ANALYSIS**")

        # Calculate performance by aircraft type
        aircraft_stats = filtered_df.groupby('aircraft_type').agg({
            'dep_delay': 'mean',
            'cancelled': 'mean',
            'flight_id': 'count'
        }).rename(columns={'flight_id': 'flights'}).round(2).sort_values('dep_delay', ascending=True)

        # Create a bar chart with enhanced styling
        fig = create_enhanced_bar_chart(
            aircraft_stats.reset_index(),
            x='dep_delay',
            y='aircraft_type',
            title="Average Delay by Aircraft Type",
            x_title="Average Delay (min)",
            y_title="Aircraft Type",
            color_scale='Blues'
        )
        
        st.plotly_chart(fig, use_container_width=True)

        # Show recommendations
        best_aircraft = aircraft_stats.index[0]
        best_delay = aircraft_stats.iloc[0]['dep_delay']
        worst_aircraft = aircraft_stats.index[-1]
        worst_delay = aircraft_stats.iloc[-1]['dep_delay']
        
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #DBEAFE 0%, #BFDBFE 100%); 
                    padding: 20px; border-radius: 12px; border: 2px solid #93C5FD;
                    margin-bottom: 20px;">
            <h4 style="color: #1E3A8A; margin-top: 0;">Performance Insights</h4>
            <p style="color: #1E3A8A; margin-bottom: 10px;">
                <strong>Best Performing:</strong> {best_aircraft} ({best_delay:.1f} min avg delay)<br>
                <strong>Worst Performing:</strong> {worst_aircraft} ({worst_delay:.1f} min avg delay)
            </p>
            <ul style="color: #1E3A8A; padding-left: 20px;">
                <li>Consider scheduling more flights with {best_aircraft} aircraft</li>
                <li>Review maintenance and operational procedures for {worst_aircraft}</li>
                <li>Analyze if specific routes affect aircraft performance</li>
                <li>Evaluate crew training and experience with different aircraft types</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    elif problem_type == "Route Congestion":
        st.markdown("**🚦 ROUTE CONGESTION ANALYSIS**")

        # Calculate route congestion
        route_congestion = filtered_df.groupby('route').agg({
            'flight_id': 'count',
            'dep_delay': 'mean'
        }).rename(columns={'flight_id': 'flights'}).round(2).sort_values('flights', ascending=False)

        # Create a bar chart for top congested routes
        fig = create_enhanced_bar_chart(
            route_congestion.head(10).reset_index(),
            x='flights',
            y='route',
            title="Top 10 Most Congested Routes",
            x_title="Number of Flights",
            y_title="Route",
            color_scale='Oranges'
        )
        
        st.plotly_chart(fig, use_container_width=True)

        # Show congestion vs delay correlation
        st.markdown("**📈 CONGESTION VS DELAY CORRELATION**")
        fig = px.scatter(
            route_congestion.reset_index(),
            x='flights',
            y='dep_delay',
            title="Route Congestion vs Average Delay",
            labels={'flights': 'Number of Flights', 'dep_delay': 'Average Delay (min)'},
            trendline="ols"
        )
        
        fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color=PLOT_FONT_COLOR, size=12),
            title=dict(font=dict(size=20, color=PLOT_FONT_COLOR), x=0.5)
        )
        
        st.plotly_chart(fig, use_container_width=True)

    elif problem_type == "Carrier Comparison":
        st.markdown("**🏆 CARRIER PERFORMANCE COMPARISON**")

        # Calculate comprehensive carrier statistics
        carrier_stats = filtered_df.groupby('carrier').agg({
            'flight_id': 'count',
            'dep_delay': 'mean',
            'cancelled': 'mean',
            'arr_delay': 'mean'
        }).rename(columns={'flight_id': 'flights'}).round(2)

        carrier_stats['on_time_performance'] = (100 - (carrier_stats['dep_delay'] / 2)).clip(0, 100)
        carrier_stats['reliability_score'] = (100 - (carrier_stats['cancelled'] * 100 + carrier_stats['dep_delay'] / 3)).clip(0, 100)

        # Create comparison charts
        col1, col2 = st.columns(2)

        with col1:
            fig = create_enhanced_bar_chart(
                carrier_stats.reset_index(),
                x='on_time_performance',
                y='carrier',
                title="On-Time Performance by Carrier",
                x_title="On-Time Performance Score",
                y_title="Carrier",
                color_scale='Greens'
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig = create_enhanced_bar_chart(
                carrier_stats.reset_index(),
                x='reliability_score',
                y='carrier',
                title="Overall Reliability Score",
                x_title="Reliability Score",
                y_title="Carrier",
                color_scale='Blues'
            )
            st.plotly_chart(fig, use_container_width=True)

        # Show detailed comparison table
        st.markdown("**📊 DETAILED CARRIER COMPARISON**")
        comparison_table = carrier_stats.sort_values('reliability_score', ascending=False)
        st.dataframe(
            comparison_table.style.applymap(lambda x: 'color: #1E3A8A; background-color: white;'),
            use_container_width=True
        )

with tab6:
    st.markdown('<p class="section-header">RAW FLIGHT DATA</p>', unsafe_allow_html=True)

    # Data preview
    st.dataframe(filtered_df.head(100))

    # Show data statistics
    st.markdown("**📊 DATASET STATISTICS**")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**NUMERICAL COLUMNS**")
        num_stats = filtered_df.select_dtypes(include=[np.number]).describe()
        # Format the numerical statistics for better display
        formatted_num_stats = num_stats.copy()
        for col in formatted_num_stats.columns:
            formatted_num_stats[col] = formatted_num_stats[col].apply(lambda x: f"{x:,.2f}" if isinstance(x, (int, float)) else str(x))
        st.dataframe(
            formatted_num_stats.style.applymap(lambda x: 'color: #1E3A8A; background-color: white;'), 
            use_container_width=True
        )

    with col2:
        st.markdown("**CATEGORICAL COLUMNS**")
        cat_stats = filtered_df.select_dtypes(include=['object']).describe()
        st.dataframe(
            cat_stats.style.applymap(lambda x: 'color: #1E3A8A; background-color: white;'), 
            use_container_width=True
        )

    # Data download option
    csv = filtered_df.to_csv(index=False)
    st.download_button(
        label="📥 DOWNLOAD FILTERED DATA AS CSV",
        data=csv,
        file_name="filtered_flight_data.csv",
        mime="text/csv",
        use_container_width=True
    )

# Footer with enhanced styling
st.markdown("---")
st.markdown("""
<div style="text-align: center; padding: 20px; background: linear-gradient(135deg, #F1F5F9 0%, #E2E8F0 100%); 
            border-radius: 12px; border: 1px solid #CBD5E1; margin-top: 30px;">
    <p style="color: #64748B; font-size: 14px; font-weight: 600;">
        <strong>Note:</strong> This dashboard uses synthetic data for demonstration purposes. 
        With real flight data, the insights would be more accurate and actionable.
    </p>
    <p style="color: #94A3B8; font-size: 12px; margin-top: 10px;">
        ✈️ Powered by Advanced Analytics & Machine Learning | Flight Data Intelligence Platform
    </p>
</div>
""", unsafe_allow_html=True)