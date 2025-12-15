# ============================================================================
# TASK 2 - TWO-DASHBOARD AI FEEDBACK SYSTEM
# Fynd AI Intern Take-Home Assessment
# ============================================================================
# Main Streamlit application with User and Admin dashboards
# ============================================================================

import streamlit as st
from llm_and_storage import AISimulationLayer, DataStore
import pandas as pd
from datetime import datetime

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="Fynd AI Feedback System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# DARK-THEMED CUSTOM STYLING
# ============================================================================

st.markdown("""
    <style>
    /* Root theme variables */
    :root {
        --bg-dark: #0e1117;
        --bg-card: #161b22;
        --bg-input: #0d1117;
        --text-primary: #e6edf3;
        --text-secondary: #8b949e;
        --accent-blue: #58a6ff;
        --accent-green: #3fb950;
        --accent-red: #f85149;
        --accent-yellow: #d29922;
        --border-color: #30363d;
    }

    /* Main container */
    .main {
        padding-top: 2rem;
        background-color: var(--bg-dark);
    }

    /* Dark themed cards */
    .dark-card {
        background-color: var(--bg-card);
        border: 1px solid var(--border-color);
        border-radius: 8px;
        padding: 1.5rem;
        margin: 1rem 0;
        color: var(--text-primary);
    }

    .dark-card h3 {
        color: var(--text-primary);
        margin-top: 0;
    }

    .dark-card p {
        color: var(--text-secondary);
        margin: 0.5rem 0;
    }

    /* Success box */
    .success-box {
        background-color: rgba(63, 185, 80, 0.1);
        border-left: 4px solid var(--accent-green);
        border-radius: 8px;
        padding: 1.5rem;
        color: var(--text-primary);
    }

    .success-box h3 {
        color: var(--accent-green);
        margin-top: 0;
    }

    /* Warning box */
    .warning-box {
        background-color: rgba(210, 153, 34, 0.1);
        border-left: 4px solid var(--accent-yellow);
        border-radius: 8px;
        padding: 1.5rem;
        color: var(--text-primary);
    }

    .warning-box h3 {
        color: var(--accent-yellow);
        margin-top: 0;
    }

    /* Info box */
    .info-box {
        background-color: rgba(88, 166, 255, 0.1);
        border-left: 4px solid var(--accent-blue);
        border-radius: 8px;
        padding: 1.5rem;
        color: var(--text-primary);
    }

    /* Metric cards */
    .metric-card {
        background-color: var(--bg-card);
        border: 1px solid var(--border-color);
        border-radius: 8px;
        padding: 1.5rem;
        text-align: center;
        color: var(--text-primary);
    }

    .metric-card .value {
        font-size: 2.5rem;
        font-weight: bold;
        color: var(--accent-blue);
        margin: 0.5rem 0;
    }

    .metric-card .label {
        font-size: 0.875rem;
        color: var(--text-secondary);
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    /* Navigation buttons */
    .nav-button {
        display: inline-block;
        width: 100%;
        padding: 1rem 1.5rem;
        margin: 0.5rem 0;
        background-color: var(--bg-card);
        color: var(--text-primary);
        border: 2px solid var(--border-color);
        border-radius: 8px;
        font-size: 1rem;
        font-weight: 500;
        cursor: pointer;
        transition: all 0.3s ease;
        text-align: left;
    }

    .nav-button:hover {
        background-color: var(--border-color);
        border-color: var(--accent-blue);
        color: var(--accent-blue);
    }

    .nav-button.active {
        background-color: var(--accent-blue);
        color: var(--bg-dark);
        border-color: var(--accent-blue);
    }

    /* Submission cards */
    .submission-card {
        background-color: var(--bg-card);
        border: 1px solid var(--border-color);
        border-radius: 8px;
        padding: 1.5rem;
        margin: 1rem 0;
        color: var(--text-primary);
    }

    .submission-card .header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 1rem;
        padding-bottom: 1rem;
        border-bottom: 1px solid var(--border-color);
    }

    .submission-card .rating {
        font-size: 1.25rem;
        color: var(--accent-yellow);
    }

    .submission-card .status {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
    }

    .submission-card .status.new {
        background-color: rgba(88, 166, 255, 0.2);
        color: var(--accent-blue);
    }

    .submission-card .status.reviewed {
        background-color: rgba(210, 153, 34, 0.2);
        color: var(--accent-yellow);
    }

    .submission-card .status.resolved {
        background-color: rgba(63, 185, 80, 0.2);
        color: var(--accent-green);
    }

    .submission-card .review-text {
        background-color: var(--bg-input);
        border-left: 3px solid var(--accent-blue);
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 4px;
        color: var(--text-primary);
    }

    .submission-card .section-label {
        font-weight: 600;
        color: var(--accent-blue);
        margin-top: 1rem;
        margin-bottom: 0.5rem;
    }

    .submission-card .section-content {
        color: var(--text-secondary);
        padding-left: 1rem;
        border-left: 2px solid var(--border-color);
        margin-bottom: 1rem;
    }

    /* Chart styling */
    .chart-container {
        background-color: var(--bg-card);
        border: 1px solid var(--border-color);
        border-radius: 8px;
        padding: 1.5rem;
        margin: 1rem 0;
    }

    /* Form inputs */
    input, textarea, select {
        background-color: var(--bg-input) !important;
        color: var(--text-primary) !important;
        border-color: var(--border-color) !important;
    }

    /* Text styling */
    h1, h2, h3 {
        color: var(--text-primary) !important;
    }

    p, span, label {
        color: var(--text-primary) !important;
    }

    /* Expander styling */
    .streamlit-expanderHeader {
        background-color: var(--bg-card);
    }

    /* Button styling */
    .stButton > button {
        background-color: var(--accent-blue);
        color: var(--bg-dark);
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }

    .stButton > button:hover {
        background-color: var(--accent-green);
    }

    /* Slider styling */
    .stSlider {
        background-color: var(--bg-card);
    }

    /* Divider styling */
    hr {
        border-color: var(--border-color);
        margin: 2rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================================
# INITIALIZE SESSION STATE & COMPONENTS
# ============================================================================

@st.cache_resource
def get_ai_simulator():
    """Initialize AI simulation layer (cached)."""
    return AISimulationLayer()

@st.cache_resource
def get_data_store():
    """Initialize data store (cached)."""
    return DataStore(filepath="task2_dashboard/data/feedback_store.json")

# Initialize page state
if "page" not in st.session_state:
    st.session_state["page"] = "Home"

# Get singleton instances
ai_sim = get_ai_simulator()
store = get_data_store()

# ============================================================================
# SIDEBAR NAVIGATION - LARGE BUTTON STYLE
# ============================================================================

with st.sidebar:
    st.image("https://cdn.worldvectorlogo.com/logos/fynd.svg", width=150)
    st.markdown("---")
    
    st.markdown("### Navigation")
    
    # Home button
    if st.button(
        "🏠  Home",
        key="btn_home",
        use_container_width=True,
        help="View dashboard overview and quick stats"
    ):
        st.session_state["page"] = "Home"
    
    # User Dashboard button
    if st.button(
        "💬  User Dashboard",
        key="btn_user",
        use_container_width=True,
        help="Submit your feedback"
    ):
        st.session_state["page"] = "User Dashboard"
    
    # Admin Dashboard button
    if st.button(
        "📊  Admin Dashboard",
        key="btn_admin",
        use_container_width=True,
        help="Manage customer feedback"
    ):
        st.session_state["page"] = "Admin Dashboard"
    
    st.markdown("---")
    st.markdown("""
    <div class="info-box">
    <p style="font-size: 0.85rem; margin: 0;">
    💡 <strong>Tip:</strong> All feedback is saved and shared between dashboards.
    </p>
    </div>
    """, unsafe_allow_html=True)

# ============================================================================
# PAGE: HOME
# ============================================================================

if st.session_state["page"] == "Home":
    st.title("🤖 Fynd AI Feedback System")
    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="dark-card">
        <h3>👤 For Users</h3>
        <p><strong>Share Your Feedback</strong></p>
        <ul>
        <li>Rate your experience (1-5 stars)</li>
        <li>Write your honest review</li>
        <li>Get an AI-generated response</li>
        </ul>
        <p>Get started in the <strong>User Dashboard</strong> →</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="dark-card">
        <h3>👨‍💼 For Admins</h3>
        <p><strong>Manage Customer Feedback</strong></p>
        <ul>
        <li>View all submitted feedback</li>
        <li>See AI-generated summaries</li>
        <li>Get actionable recommendations</li>
        </ul>
        <p>View analytics in the <strong>Admin Dashboard</strong> →</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    analytics = store.get_analytics()

    st.subheader("📈 Quick Stats")
    
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
        <div class="label">Total Submissions</div>
        <div class="value">{analytics['total']}</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        avg_rating = analytics['avg_rating']
        stars = "⭐" * int(avg_rating) if avg_rating > 0 else "No data"
        st.markdown(f"""
        <div class="metric-card">
        <div class="label">Avg Rating</div>
        <div class="value">{avg_rating:.1f}</div>
        <div style="font-size: 1.25rem; margin-top: 0.5rem;">{stars}</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card">
        <div class="label">New Feedback</div>
        <div class="value">{analytics['new_count']}</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="metric-card">
        <div class="label">Resolved</div>
        <div class="value">{analytics['resolved_count']}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div class="dark-card">
    <h3>How It Works</h3>
    <ol>
    <li><strong>User Submits Feedback</strong> - Rate and write your experience</li>
    <li><strong>AI Analyzes</strong> - Get instant feedback response</li>
    <li><strong>Data Stored</strong> - Feedback saved to shared database</li>
    <li><strong>Admin Reviews</strong> - Admins see summaries and recommendations</li>
    <li><strong>Action Taken</strong> - Team acts on feedback to improve</li>
    </ol>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div class="success-box">
    <h3>✅ All Systems Operational</h3>
    <p>The Fynd AI Feedback System is running smoothly. All data is securely stored and shared between dashboards.</p>
    </div>
    """, unsafe_allow_html=True)

# ============================================================================
# PAGE: USER DASHBOARD
# ============================================================================

elif st.session_state["page"] == "User Dashboard":
    st.title("💬 Share Your Feedback")
    st.markdown("We'd love to hear about your experience!")
    st.markdown("---")

    with st.form("feedback_form", clear_on_submit=True):
        st.subheader("📝 Your Feedback")

        rating = st.select_slider(
            "How would you rate your experience?",
            options=[1, 2, 3, 4, 5],
            value=3,
            format_func=lambda x: "⭐" * x
        )

        review_text = st.text_area(
            "Tell us more (optional):",
            placeholder="Share what went well, what could improve, or anything else you'd like us to know...",
            height=120,
            max_chars=500
        )

        col1, col2 = st.columns([1, 4])
        with col1:
            submit_button = st.form_submit_button("📤 Submit Feedback", use_container_width=True)

    if submit_button:
        if not review_text.strip():
            st.markdown("""
            <div class="warning-box">
            <h3>⚠️ Please Provide Review Text</h3>
            <p>Please write a review before submitting.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            ai_response = ai_sim.generate_user_response(rating, review_text)
            ai_summary = ai_sim.generate_summary(rating, review_text)
            ai_action = ai_sim.generate_recommended_action(rating, review_text)

            submission = store.add_submission(
                rating=rating,
                review=review_text,
                ai_response=ai_response,
                ai_summary=ai_summary,
                ai_action=ai_action
            )

            st.markdown(f"""
            <div class="success-box">
            <h3>✅ Thank You for Your Feedback!</h3>
            <p><strong>Your Rating:</strong> {'⭐' * rating}</p>
            <p><strong>Submission ID:</strong> #{submission['id']}</p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("---")
            st.subheader("💬 Our Response:")
            st.markdown(f"""
            <div class="dark-card">
            <p>{ai_response}</p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("---")
            st.markdown("""
            <div class="info-box">
            <p>Your feedback has been saved and will be reviewed by our team. We appreciate your input and will use it to improve our service!</p>
            </div>
            """, unsafe_allow_html=True)

# ============================================================================
# PAGE: ADMIN DASHBOARD
# ============================================================================

elif st.session_state["page"] == "Admin Dashboard":
    st.title("📊 Admin Dashboard")
    st.markdown("Manage and analyze all customer feedback")
    st.markdown("---")

    submissions = store.get_all_submissions()
    analytics = store.get_analytics()

    st.subheader("📈 Analytics Overview")

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
        <div class="label">Total Feedback</div>
        <div class="value">{analytics['total']}</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card">
        <div class="label">Avg Rating</div>
        <div class="value">{analytics['avg_rating']:.2f}</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card">
        <div class="label">New</div>
        <div class="value">{analytics['new_count']}</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="metric-card">
        <div class="label">Reviewed</div>
        <div class="value">{analytics['reviewed_count']}</div>
        </div>
        """, unsafe_allow_html=True)

    with col5:
        st.markdown(f"""
        <div class="metric-card">
        <div class="label">Resolved</div>
        <div class="value">{analytics['resolved_count']}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.subheader("⭐ Rating Distribution")

    dist = analytics["rating_distribution"]
    rating_df = pd.DataFrame({
        "Rating": ["1 ⭐", "2 ⭐", "3 ⭐", "4 ⭐", "5 ⭐"],
        "Count": [dist[1], dist[2], dist[3], dist[4], dist[5]]
    })

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown('<div class="chart-container">', unsafe_allow_html=True)
        st.bar_chart(data=rating_df.set_index("Rating"), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="chart-container">', unsafe_allow_html=True)
        st.dataframe(rating_df, use_container_width=True, hide_index=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("---")

    st.subheader("📋 All Feedback Submissions")

    if not submissions:
        st.markdown("""
        <div class="info-box">
        <p>No feedback submissions yet. Check back later!</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        submissions_sorted = sorted(
            submissions,
            key=lambda x: x.get("timestamp", ""),
            reverse=True
        )

        for submission in submissions_sorted:
            sub_id = submission.get("id")
            rating = submission.get("rating", 0)
            review = submission.get("review", "")
            ai_summary = submission.get("ai_summary", "No summary")
            ai_action = submission.get("ai_action", "No action")
            status = submission.get("status", "new")
            timestamp = submission.get("timestamp", "")

            status_emoji = {
                "new": "🔵",
                "reviewed": "🟡",
                "resolved": "🟢"
            }.get(status, "⚪")

            status_class = {
                "new": "new",
                "reviewed": "reviewed",
                "resolved": "resolved"
            }.get(status, "new")

            try:
                dt = datetime.fromisoformat(timestamp)
                time_str = dt.strftime("%b %d, %Y at %I:%M %p")
            except:
                time_str = timestamp

            with st.expander(
                f"{status_emoji} #{sub_id} • {'⭐' * rating} • {time_str}",
                expanded=False
            ):
                st.markdown(f"""
                <div class="submission-card">
                <div class="header">
                <div class="rating">{'⭐' * rating}</div>
                <div class="status {status_class}">{status.upper()}</div>
                </div>
                
                <div class="section-label">📝 Customer Review</div>
                <div class="review-text">
                {review}
                </div>
                
                <div class="section-label">🤖 AI Summary</div>
                <div class="section-content">
                {ai_summary}
                </div>
                
                <div class="section-label">💡 Recommended Action</div>
                <div class="section-content">
                {ai_action}
                </div>
                </div>
                """, unsafe_allow_html=True)

                col1, col2 = st.columns([3, 1])

                with col1:
                    pass

                with col2:
                    new_status = st.selectbox(
                        "Update status:",
                        ["new", "reviewed", "resolved"],
                        index=["new", "reviewed", "resolved"].index(status),
                        key=f"status_{sub_id}",
                        label_visibility="collapsed"
                    )

                    if new_status != status:
                        store.update_submission_status(sub_id, new_status)
                        st.success(f"Status updated to '{new_status}'")
                        st.rerun()

    st.markdown("---")

    st.subheader("🛠️ Admin Controls")

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("🔄 Refresh Data", use_container_width=True):
            st.rerun()

    with col2:
        if st.button("📥 Export as CSV", use_container_width=True):
            df = pd.DataFrame(submissions)
            csv = df.to_csv(index=False)
            st.download_button(
                label="Download CSV",
                data=csv,
                file_name="feedback_submissions.csv",
                mime="text/csv",
                use_container_width=True
            )

    with col3:
        if st.button("⚙️ Advanced Options", use_container_width=True):
            st.session_state["show_danger_zone"] = not st.session_state.get("show_danger_zone", False)

    if st.session_state.get("show_danger_zone", False):
        st.markdown("""
        <div class="warning-box">
        <h3>⚠️ Danger Zone</h3>
        <p>These are administrative actions. Use with caution.</p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("🗑️ Clear All Data", use_container_width=True):
            if st.checkbox("I understand this will delete all feedback. Confirm:"):
                store.clear_all()
                st.markdown("""
                <div class="success-box">
                <h3>✅ All data cleared</h3>
                </div>
                """, unsafe_allow_html=True)
                st.rerun()

# ============================================================================
# END OF APP
# ============================================================================
