import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import streamlit.components.v1 as components

# ==================== PAGE CONFIG ====================

st.set_page_config(
    page_title="AirVista | Airfare Predictor",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "airfare_model.pkl"

# Find the dataset anywhere inside the project directory.
DATA_FILES = list(BASE_DIR.rglob("Clean_Dataset.csv"))
DATA_PATH = DATA_FILES[0] if DATA_FILES else None

# ==================== DAY / NIGHT MODE ====================

if "night_mode" not in st.session_state:
    st.session_state.night_mode = False

# ==================== THEME COLORS ====================

if st.session_state.night_mode:
    PAGE_BG = "#0b1220"
    TEXT = "#e5ecf7"
    MUTED = "#a6b4ca"
    CARD = "#162238"
    BORDER = "#2a3a55"
    INPUT_BG = "#101b2d"
    SHADOW = "0 8px 35px rgba(0,0,0,0.18)"
else:
    PAGE_BG = "#f4f7fc"
    TEXT = "#172747"
    MUTED = "#748097"
    CARD = "#ffffff"
    BORDER = "#e5eaf3"
    INPUT_BG = "#ffffff"
    SHADOW = "0 8px 35px rgba(24,48,91,0.06)"

# ==================== CUSTOM CSS ====================

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {{
    font-family: 'Inter', sans-serif;
}}

.stApp {{
    background: {PAGE_BG};
    color: {TEXT};
}}

.block-container {{
    max-width: 1250px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}}

#MainMenu, footer, header {{
    visibility: hidden;
}}

.brand {{
    font-size: 30px;
    font-weight: 800;
    color: {TEXT};
    letter-spacing: -1px;
}}

.brand span {{
    color: #4169e1;
}}

.section-title {{
    font-size: 26px;
    color: {TEXT};
    font-weight: 800;
    margin-top: 24px;
    margin-bottom: 5px;
}}

.section-subtitle {{
    color: {MUTED};
    font-size: 14px;
    margin-bottom: 20px;
}}

.hero {{
    padding: 42px;
    border-radius: 25px;
    background: linear-gradient(120deg, #10264d, #284dc4 65%, #5279f4);
    color: white;
    margin: 22px 0 30px;
}}

.hero h1 {{
    color: white;
    font-size: clamp(32px, 4vw, 48px);
    line-height: 1.15;
    font-weight: 800;
    letter-spacing: -1.5px;
}}

.hero p {{
    color: #e2eaff;
    font-size: 16px;
    line-height: 1.8;
    max-width: 650px;
}}

.hero-tag {{
    display: inline-block;
    padding: 7px 13px;
    border: 1px solid rgba(255,255,255,0.35);
    border-radius: 30px;
    font-size: 12px;
    margin-bottom: 16px;
}}

div[data-testid="stForm"] {{
    background: {CARD};
    border: 1px solid {BORDER};
    padding: 26px;
    border-radius: 22px;
    box-shadow: {SHADOW};
}}

div[data-testid="stSelectbox"] label,
div[data-testid="stNumberInput"] label,
div[data-testid="stWidgetLabel"] p {{
    color: {TEXT};
    font-weight: 600;
}}

div[data-baseweb="select"] > div,
div[data-testid="stNumberInput"] input {{
    background: {INPUT_BG};
    color: {TEXT};
    border-color: {BORDER};
}}

div[data-baseweb="popover"],
div[data-baseweb="menu"] {{
    background: {CARD};
}}

.stButton > button,
.stFormSubmitButton > button {{
    background: #4169e1;
    color: white;
    border: none;
    border-radius: 12px;
    padding: 13px 18px;
    font-weight: 700;
    min-height: 48px;
    transition: 0.2s ease;
}}

.stButton > button:hover,
.stFormSubmitButton > button:hover {{
    background: #284dc4;
    color: white;
    border: none;
}}

.result-card {{
    background: linear-gradient(135deg, #142c57, #4169e1);
    padding: 30px;
    border-radius: 22px;
    color: white;
    margin: 24px 0;
    box-shadow: 0 12px 30px rgba(44,78,180,0.18);
}}

.result-label {{
    color: #dbe5ff;
    font-size: 13px;
    font-weight: 600;
    letter-spacing: 1.5px;
}}

.result-price {{
    color: white;
    font-size: clamp(34px, 5vw, 48px);
    font-weight: 800;
    margin: 10px 0;
}}

.result-route {{
    color: #e0e8ff;
    font-size: 15px;
}}

.feature-card {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 17px;
    padding: 20px;
    min-height: 120px;
}}

.feature-icon {{
    font-size: 25px;
    margin-bottom: 8px;
}}

.feature-title {{
    color: {TEXT};
    font-weight: 700;
    font-size: 15px;
}}

.feature-description {{
    color: {MUTED};
    font-size: 13px;
    margin-top: 5px;
}}

.footer {{
    text-align: center;
    color: {MUTED};
    font-size: 13px;
    padding: 35px 0 10px;
}}

hr {{
    border-color: {BORDER};
}}

[data-testid="stMetric"] {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 14px;
    padding: 14px;
}}

[data-testid="stMetricLabel"],
[data-testid="stMetricValue"],
[data-testid="stCaptionContainer"] {{
    color: {TEXT};
}}

div[data-testid="stAlert"] {{
    border-radius: 12px;
}}
</style>
""", unsafe_allow_html=True)

# ==================== HEADER AND THEME TOGGLE ====================

header_left, header_right = st.columns([3, 1])

with header_left:
    st.markdown(
        '<div class="brand">✈ Air<span>Vista</span></div>',
        unsafe_allow_html=True
    )
    st.caption("SMART AIRFARE ESTIMATION")

with header_right:
    st.toggle(
        "🌙 Night mode",
        key="night_mode",
        help="Switch between light and dark appearance."
    )

# ==================== LOAD MODEL AND DATASET CATEGORIES ====================

@st.cache_resource
def load_model(model_path):
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}. "
            "Make sure model/airfare_model.pkl exists."
        )
    return joblib.load(model_path)

@st.cache_data
def load_categories(data_path):
    if not data_path or not Path(data_path).exists():
        raise FileNotFoundError(
            "Clean_Dataset.csv was not found inside the project folder."
        )

    data = pd.read_csv(data_path)

    required_columns = [
        "airline", "source_city", "destination_city",
        "departure_time", "arrival_time", "stops", "class"
    ]

    missing_columns = [
        col for col in required_columns if col not in data.columns
    ]
    if missing_columns:
        raise ValueError(f"Missing dataset columns: {missing_columns}")

    return {
        col: sorted(data[col].dropna().unique().tolist())
        for col in required_columns
    }

try:
    model = load_model(str(MODEL_PATH))
    categories = load_categories(str(DATA_PATH) if DATA_PATH else None)
except Exception as error:
    st.error(f"Unable to load project files: {error}")
    st.stop()

# ==================== HERO SECTION ====================

st.markdown("""
<div class="hero">
    <div class="hero-tag">✦ SMART TRAVEL EXPERIENCE</div>
    <h1>Every journey starts<br>with a smarter price.</h1>
    <p>
        Plan your next adventure with confidence.
        Enter your flight details and let machine learning
        estimate your ticket price in seconds.
    </p>
</div>
""", unsafe_allow_html=True)

# ==================== AIRLINE IMAGE CAROUSEL ====================

st.markdown(
    '<div class="section-title">Explore Airlines &amp; Destinations</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="section-subtitle">'
    'Explore six travel experiences in an automatic image carousel.'
    '</div>',
    unsafe_allow_html=True
)

components.html("""
<!DOCTYPE html>
<html>
<head>
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<style>
* { box-sizing: border-box; }
body { margin: 0; font-family: Arial, sans-serif; background: transparent; }
.carousel {
    position: relative; width: 100%; height: 330px; overflow: hidden;
    border-radius: 20px; background: #142c57;
}
.slide {
    position: absolute; inset: 0; opacity: 0;
    transition: opacity 0.8s ease;
}
.slide.active { opacity: 1; }
.slide img { width: 100%; height: 100%; object-fit: cover; display: block; }
.overlay {
    position: absolute; inset: 0;
    background: linear-gradient(90deg, rgba(8,22,48,.90),
        rgba(8,22,48,.35), rgba(8,22,48,.05));
}
.caption { position: absolute; left: 6%; bottom: 58px; color: white; max-width: 70%; }
.tag {
    display: inline-block; background: rgba(255,255,255,.18);
    border: 1px solid rgba(255,255,255,.4); padding: 7px 12px;
    border-radius: 20px; font-size: 12px; margin-bottom: 12px;
}
.caption h2 { font-size: clamp(24px,4vw,38px); margin: 0 0 10px; }
.caption p { font-size: 15px; line-height: 1.5; margin: 0; color: #e7edff; }
.arrow {
    position: absolute; top: 45%; border: none; border-radius: 50%;
    width: 42px; height: 42px; cursor: pointer; color: white;
    background: rgba(255,255,255,.24); font-size: 25px; z-index: 5;
}
.arrow:hover { background: rgba(255,255,255,.45); }
.prev { left: 15px; } .next { right: 15px; }
.dots {
    position: absolute; bottom: 20px; width: 100%; display: flex;
    justify-content: center; gap: 9px; z-index: 5;
}
.dot {
    width: 9px; height: 9px; border-radius: 20px; border: none;
    background: rgba(255,255,255,.55); cursor: pointer; padding: 0;
}
.dot.active { width: 26px; background: white; }
@media (max-width: 600px) {
    .carousel { height: 280px; }
    .caption { left: 7%; bottom: 55px; max-width: 78%; }
    .caption p { font-size: 13px; }
    .arrow { width: 34px; height: 34px; }
}
</style>
</head>
<body>
<div class="carousel">
    <div class="slide active">
        <img src="https://images.unsplash.com/photo-1436491865332-7a61a109cc05?auto=format&fit=crop&w=1600&q=85" alt="Passenger aircraft">
        <div class="overlay"></div><div class="caption">
        <div class="tag">✈ AIR INDIA</div><h2>Fly Beyond Limits</h2>
        <p>Discover new destinations and plan your journey with confidence.</p></div>
    </div>
    <div class="slide">
        <img src="https://images.unsplash.com/photo-1542296332-2e4473faf563?auto=format&fit=crop&w=1600&q=85" alt="Airplane ready for departure">
        <div class="overlay"></div><div class="caption">
        <div class="tag">✈ INDIGO</div><h2>Your Next Adventure</h2>
        <p>Explore your options and estimate your airfare before travelling.</p></div>
    </div>
    <div class="slide">
        <img src="https://images.unsplash.com/photo-1569154941061-e231b4725ef1?auto=format&fit=crop&w=1600&q=85" alt="Commercial airplane">
        <div class="overlay"></div><div class="caption">
        <div class="tag">✈ VISTARA</div><h2>Travel in Comfort</h2>
        <p>Compare trip preferences and discover an estimated ticket price.</p></div>
    </div>
    <div class="slide">
        <img src="https://images.unsplash.com/photo-1474302770737-173ee21bab63?auto=format&fit=crop&w=1600&q=85" alt="Airliner in flight">
        <div class="overlay"></div><div class="caption">
        <div class="tag">✈ SPICEJET</div><h2>Make Every Trip Count</h2>
        <p>Plan smarter with an AI-powered airfare estimation experience.</p></div>
    </div>
    <div class="slide">
        <img src="https://images.unsplash.com/photo-1512453979798-5ea266f8880c?auto=format&fit=crop&w=1600&q=85" alt="Dubai travel destination">
        <div class="overlay"></div><div class="caption">
        <div class="tag">✈ TRAVEL INSPIRATION</div><h2>Discover New Horizons</h2>
        <p>Find inspiration for your next destination and adventure.</p></div>
    </div>
    <div class="slide">
        <img src="https://images.unsplash.com/photo-1506015391300-4802dc74de2e?auto=format&fit=crop&w=1600&q=85" alt="Airplane wing above clouds">
        <div class="overlay"></div><div class="caption">
        <div class="tag">✈ AIRVISTA</div><h2>A Smarter Way to Fly</h2>
        <p>Get an instant machine-learning estimate for your journey.</p></div>
    </div>
    <button class="arrow prev" onclick="moveSlide(-1)" aria-label="Previous slide">&#8249;</button>
    <button class="arrow next" onclick="moveSlide(1)" aria-label="Next slide">&#8250;</button>
    <div class="dots" id="dots"></div>
</div>
<script>
const slides = document.querySelectorAll(".slide");
const dotsContainer = document.getElementById("dots");
let current = 0;
let timer;
slides.forEach((slide, index) => {
    const dot = document.createElement("button");
    dot.className = index === 0 ? "dot active" : "dot";
    dot.setAttribute("aria-label", "Show slide " + (index + 1));
    dot.onclick = () => { showSlide(index); startTimer(); };
    dotsContainer.appendChild(dot);
});
const dots = dotsContainer.querySelectorAll(".dot");
function showSlide(index) {
    current = (index + slides.length) % slides.length;
    slides.forEach((slide, i) => {
        slide.classList.toggle("active", i === current);
        dots[i].classList.toggle("active", i === current);
    });
}
function moveSlide(direction) { showSlide(current + direction); startTimer(); }
function startTimer() {
    clearInterval(timer);
    timer = setInterval(() => showSlide(current + 1), 4500);
}
startTimer();
</script>
</body>
</html>
""", height=345, scrolling=False)

# ==================== FLIGHT ESTIMATOR ====================

st.markdown(
    '<div class="section-title">Estimate your airfare</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="section-subtitle">'
    'Enter your journey details to receive an estimated ticket price.'
    '</div>',
    unsafe_allow_html=True
)

with st.form("fare_prediction_form"):
    st.markdown("#### 🛫 Departure details")
    col1, col2, col3 = st.columns(3)

    with col1:
        airline = st.selectbox("Airline", categories["airline"])
    with col2:
        source_city = st.selectbox("From", categories["source_city"])
    with col3:
        departure_time = st.selectbox(
            "Departure time", categories["departure_time"]
        )

    st.markdown("---")
    st.markdown("#### 🛬 Arrival details")
    col4, col5, col6 = st.columns(3)

    destination_options = [
        city for city in categories["destination_city"]
        if city != source_city
    ]

    with col4:
        destination_city = st.selectbox("To", destination_options)
    with col5:
        arrival_time = st.selectbox(
            "Arrival time", categories["arrival_time"]
        )
    with col6:
        stops = st.selectbox("Number of stops", categories["stops"])

    st.markdown("---")
    st.markdown("#### 🎫 Trip preferences")
    col7, col8, col9 = st.columns(3)

    with col7:
        flight_class = st.selectbox("Travel class", categories["class"])
    with col8:
        duration = st.number_input(
            "Flight duration (hours)",
            min_value=0.5, max_value=30.0, value=2.5, step=0.5
        )
    with col9:
        days_left = st.number_input(
            "Days before departure",
            min_value=1, max_value=49, value=20, step=1
        )

    submitted = st.form_submit_button(
        "✦ Predict My Airfare",
        use_container_width=True
    )

# ==================== PREDICTION RESULT ====================

if submitted:
    if source_city == destination_city:
        st.error("Please select different departure and destination cities.")
    else:
        flight_data = pd.DataFrame([{
            "airline": airline,
            "source_city": source_city,
            "destination_city": destination_city,
            "departure_time": departure_time,
            "arrival_time": arrival_time,
            "stops": stops,
            "class": flight_class,
            "duration": duration,
            "days_left": days_left
        }])

        try:
            predicted_price = float(model.predict(flight_data)[0])

            st.markdown(f"""
            <div class="result-card">
                <div class="result-label">YOUR ESTIMATED FLIGHT FARE</div>
                <div class="result-price">₹{predicted_price:,.0f}</div>
                <div class="result-route">
                    {airline} &nbsp; · &nbsp; {source_city} → {destination_city}
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("#### Your journey summary")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Airline", airline)
            m2.metric("Travel class", flight_class)
            m3.metric("Duration", f"{duration:g} hours")
            m4.metric("Days before departure", int(days_left))

            st.success("Airfare prediction completed successfully.")
            st.caption(
                "This is a machine-learning estimate based on your trained "
                "model, not a live airline quote."
            )
        except Exception as error:
            st.error(f"Prediction failed: {error}")

# ==================== FEATURE CARDS ====================

st.markdown(
    '<div class="section-title">Why use AirVista?</div>',
    unsafe_allow_html=True
)
st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

feature1, feature2, feature3 = st.columns(3)

with feature1:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">⚡</div>
        <div class="feature-title">Instant estimates</div>
        <div class="feature-description">
            Generate a predicted airfare in seconds.
        </div>
    </div>
    """, unsafe_allow_html=True)

with feature2:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">🤖</div>
        <div class="feature-title">Machine learning</div>
        <div class="feature-description">
            Predictions powered by your trained regression model.
        </div>
    </div>
    """, unsafe_allow_html=True)

with feature3:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">🧳</div>
        <div class="feature-title">Flexible trip details</div>
        <div class="feature-description">
            Explore estimates for different flight preferences.
        </div>
    </div>
    """, unsafe_allow_html=True)

# ==================== FOOTER ====================

st.markdown("""
<div class="footer">
    <strong>AirVista</strong> · Airfare Price Prediction<br>
    Built with Python, Streamlit and Machine Learning
</div>
""", unsafe_allow_html=True)
