import streamlit as st
import time

st.set_page_config(
    page_title="Mira — Mental Health Companion",
    page_icon="🌿",
    layout="centered",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Lora:ital,wght@0,400;0,500;1,400&family=Inter:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Dark calming background */
.stApp {
    background: #1a2332 !important;
    min-height: 100vh;
}

section[data-testid="stMain"] {
    background: #1a2332 !important;
}

/* Hide streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 720px;
    background: transparent !important;
}

/* All text default color */
p, span, label, div { color: #c8d8c8; }

/* Mira header */
.mira-header { text-align: center; padding: 2rem 0 1rem; }
.mira-avatar {
    width: 80px; height: 80px;
    background: linear-gradient(135deg, #3d6b5e, #5a4a7a);
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 2rem;
    margin: 0 auto 1rem;
    box-shadow: 0 4px 24px rgba(61,107,94,0.4);
}
.mira-name {
    font-family: 'Lora', serif;
    font-size: 2rem;
    font-weight: 500;
    color: #a8d4b8 !important;
    margin: 0;
}
.mira-title {
    font-size: 0.85rem;
    color: #6a9a7a !important;
    font-weight: 300;
    letter-spacing: 0.06em;
    margin-top: 0.3rem;
}

/* Chat bubbles */
.chat-container { display: flex; flex-direction: column; gap: 1.2rem; margin: 1.5rem 0; }

.mira-bubble { display: flex; align-items: flex-start; gap: 0.8rem; }
.mira-bubble-avatar {
    width: 36px; height: 36px; min-width: 36px;
    background: linear-gradient(135deg, #3d6b5e, #5a4a7a);
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 1rem;
}
.mira-text {
    background: #243040;
    border: 1px solid #2e4a3e;
    border-radius: 18px 18px 18px 4px;
    padding: 1rem 1.2rem;
    font-family: 'Lora', serif;
    font-size: 1.05rem;
    line-height: 1.75;
    color: #c8d8c8 !important;
    box-shadow: 0 2px 16px rgba(0,0,0,0.3);
    max-width: 85%;
}

.user-bubble { display: flex; justify-content: flex-end; }
.user-text {
    background: linear-gradient(135deg, #2d5a4a, #3d4a6a);
    border-radius: 18px 18px 4px 18px;
    padding: 0.8rem 1.2rem;
    font-size: 1rem;
    line-height: 1.6;
    color: #d8ecd8 !important;
    box-shadow: 0 2px 12px rgba(0,0,0,0.3);
    max-width: 75%;
}

/* Status */
.status-row { display: flex; align-items: center; gap: 0.5rem; margin: 0.5rem 0; }
.status-dot {
    width: 8px; height: 8px; border-radius: 50%;
    background: #5a9a7a;
    animation: pulse 2s infinite;
}
@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.3} }
.status-text { font-size: 0.78rem; color: #5a8a6a !important; font-weight: 300; }

/* Progress */
.progress-wrap {
    background: rgba(90,154,122,0.15);
    border-radius: 10px; height: 3px;
    margin: 0.5rem 0 1.5rem; overflow: hidden;
}
.progress-fill {
    height: 100%;
    background: linear-gradient(90deg, #3d6b5e, #5a4a7a);
    border-radius: 10px; transition: width 0.5s ease;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #3d6b5e, #5a4a7a) !important;
    color: #d8ecd8 !important;
    border: none !important;
    border-radius: 50px !important;
    padding: 0.75rem 2rem !important;
    font-size: 1rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.02em !important;
    box-shadow: 0 4px 16px rgba(0,0,0,0.4) !important;
    width: 100% !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(0,0,0,0.5) !important;
}

/* Form inputs */
.stTextInput > div > div > input {
    background: #243040 !important;
    border: 1px solid #2e4a3e !important;
    border-radius: 10px !important;
    color: #c8d8c8 !important;
    padding: 0.6rem 1rem !important;
}
.stSlider > div { color: #c8d8c8 !important; }
.stSlider [data-baseweb="slider"] div { background: #3d6b5e !important; }

/* Form submit button */
.stFormSubmitButton > button {
    background: linear-gradient(135deg, #3d6b5e, #5a4a7a) !important;
    color: #d8ecd8 !important;
    border: none !important;
    border-radius: 50px !important;
    padding: 0.75rem 2rem !important;
    font-size: 1rem !important;
    font-weight: 500 !important;
    width: 100% !important;
    box-shadow: 0 4px 16px rgba(0,0,0,0.4) !important;
    margin-top: 0.5rem !important;
}

/* Report cards */
.report-card {
    background: #243040;
    border: 1px solid #2e4a3e;
    border-radius: 16px;
    padding: 1.2rem 1.5rem;
    margin: 0.6rem 0;
}
.report-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #5a9a7a !important;
    margin-bottom: 0.4rem;
}
.report-value {
    font-family: 'Lora', serif;
    font-size: 1.4rem;
    font-weight: 500;
    color: #a8d4b8 !important;
}

/* Expander */
.streamlit-expanderHeader {
    background: #243040 !important;
    border-radius: 10px !important;
    color: #c8d8c8 !important;
}
.streamlit-expanderContent {
    background: #1e2a3a !important;
    border: 1px solid #2e4a3e !important;
}

/* Alerts */
.stWarning, .stInfo, .stSuccess {
    background: #243040 !important;
    border-radius: 10px !important;
    color: #c8d8c8 !important;
}

.soft-divider {
    border: none;
    border-top: 1px solid #2e4a3e;
    margin: 1.5rem 0;
}
</style>
""", unsafe_allow_html=True)

# ── Import runner at top level (fixes button unresponsive issue) ──────────────
from modules.module10_interface import SessionRunner

# ── Session state ─────────────────────────────────────────────────────────────
for key, default in {
    "runner": None,
    "messages": [],
    "turn_results": [],
    "session_complete": False,
    "final_report": None,
    "started": False,
    "current_question": None,
    "participant_id": "P001",
    "record_secs": 10,
    "max_turns": 12,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ── Mira dialogue helpers ─────────────────────────────────────────────────────
MIRA_TRANSITIONS = {
    "probe_sleep":          "Thank you for sharing that with me.",
    "probe_energy":         "I appreciate your honesty.",
    "probe_anhedonia":      "What you're sharing takes real courage.",
    "probe_mood":           "I hear you, and I'm here with you.",
    "probe_concentration":  "You're doing really well.",
    "probe_social":         "Thank you for trusting me with this.",
    "probe_worthlessness":  "I'm here with you. Take your time with this one.",
    "empathy_response":     "",
    "escalate":             "I want you to know I take what you've shared very seriously.",
    "close_screening":      "You've been wonderfully open today.",
}

def mira_message(text):
    st.markdown(f"""
    <div class="mira-bubble">
        <div class="mira-bubble-avatar">🌿</div>
        <div class="mira-text">{text}</div>
    </div>
    """, unsafe_allow_html=True)

def user_message(text):
    st.markdown(f"""
    <div class="user-bubble">
        <div class="user-text">{text}</div>
    </div>
    """, unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="mira-header">
    <div class="mira-avatar">🌿</div>
    <p class="mira-name">Mira</p>
    <p class="mira-title">Mental Health Companion · Powered by DepDial</p>
</div>
""", unsafe_allow_html=True)

# ── Page 1: Welcome ───────────────────────────────────────────────────────────
if not st.session_state.started:
    st.markdown('<div class="chat-container">', unsafe_allow_html=True)
    mira_message("Hi, I'm Mira. I'm here to listen and have a gentle conversation with you today. There are no right or wrong answers — just speak from the heart. 🌿")
    mira_message("Everything you share is confidential. Take your time, breathe, and know that you're in a safe space.")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<hr class="soft-divider">', unsafe_allow_html=True)
    st.markdown("**Before we begin:**")

    st.session_state.participant_id = st.text_input(
        "Your name or participant ID", value="P001"
    )
    col1, col2 = st.columns(2)
    with col1:
        st.session_state.record_secs = st.slider(
            "Response time (seconds)", 5, 30, 10
        )
    with col2:
        st.session_state.max_turns = st.slider(
            "Conversation length", 6, 20, 12
        )

    st.caption(
        "🎙 Make sure your microphone and webcam are connected "
        "and you are in a quiet, private space."
    )

    if st.button("I'm ready to begin →"):
        with st.spinner("Mira is preparing for you..."):
            st.session_state.runner = SessionRunner(
                output_dir="outputs",
                whisper_model="base",
                record_seconds=st.session_state.record_secs,
                min_turns=4,
                max_turns=st.session_state.max_turns,
            )
            st.session_state.started = True
            st.session_state.messages = [
                {"role": "mira", "text": "Wonderful. Let's begin whenever you feel ready. I'll ask you a few questions — there's no rush at all."},
                {"role": "mira", "text": "How have you been feeling lately — emotionally, mentally, day to day?"}
            ]
            st.session_state.current_question = (
                "How have you been feeling lately — emotionally, mentally, day to day?"
            )
        st.rerun()

# ── Page 2: Active conversation ───────────────────────────────────────────────
elif not st.session_state.session_complete:
    runner = st.session_state.runner
    turn_num = runner.policy.turn_count
    max_t = runner.policy.max_turns

    pct = int((turn_num / max_t) * 100)
    st.markdown(f"""
    <div class="progress-wrap">
        <div class="progress-fill" style="width:{pct}%"></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="chat-container">', unsafe_allow_html=True)
    for msg in st.session_state.messages:
        if msg["role"] == "mira":
            mira_message(msg["text"])
        else:
            user_message(msg["text"])
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="status-row">
        <div class="status-dot"></div>
        <span class="status-text">Mira is listening</span>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([4, 1])
    with col1:
        if st.button(
            f"🔴  Speak my response  ({runner.record_seconds}s)"
        ):
            question = st.session_state.current_question
            with st.spinner(
                f"🎙 Recording {runner.record_seconds}s — speak naturally..."
            ):
                turn_result = runner.record_and_analyze(
                    question_text=question,
                    participant_id=st.session_state.participant_id
                )

            st.session_state.messages.append({
                "role": "user",
                "text": f"*[Response recorded — {runner.record_seconds}s]*"
            })

            strategy = turn_result["strategy"]
            transition = MIRA_TRANSITIONS.get(strategy, "")

            if strategy == "empathy_response":
                next_text = turn_result["question"]
            elif strategy == "close_screening":
                next_text = (
                    "You've been wonderfully open today. Our conversation has "
                    "given me a great deal to reflect on. I'm now preparing a "
                    "summary for your care team."
                )
            elif strategy == "escalate":
                next_text = (
                    "I want to pause here. What you've shared sounds very serious "
                    "and I'm genuinely concerned about you. "
                    + turn_result["question"]
                )
            else:
                next_text = (
                    (transition + " " if transition else "")
                    + turn_result["question"]
                )

            st.session_state.messages.append({"role": "mira", "text": next_text})
            st.session_state.turn_results.append(turn_result)

            if turn_result["screening_complete"]:
                st.session_state.session_complete = True
                with st.spinner("Mira is preparing your wellbeing summary..."):
                    prediction, report, summary = runner.finalize_session()
                    st.session_state.final_report = (prediction, report, summary)
            else:
                st.session_state.current_question = turn_result["question"]

            st.rerun()

    with col2:
        if st.button("End"):
            st.session_state.session_complete = True
            with st.spinner("Preparing report..."):
                prediction, report, summary = runner.finalize_session()
                st.session_state.final_report = (prediction, report, summary)
            st.rerun()

# ── Page 3: Final report ──────────────────────────────────────────────────────
else:
    prediction, report, summary = st.session_state.final_report

    st.markdown('<div class="chat-container">', unsafe_allow_html=True)
    for msg in st.session_state.messages:
        if msg["role"] == "mira":
            mira_message(msg["text"])
        else:
            user_message(msg["text"])
    mira_message(
        "Thank you so much for trusting me today. It means a great deal. "
        "Here is a gentle summary of what we explored together. 🌿"
    )
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<hr class="soft-divider">', unsafe_allow_html=True)
    st.markdown(
        '<p style="font-family:Lora,serif;font-size:1.2rem;'
        'color:#a8d4b8;">🌿 Wellbeing Summary</p>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""<div class="report-card">
            <div class="report-label">Assessment</div>
            <div class="report-value">{prediction['depression_label']}</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""<div class="report-card">
            <div class="report-label">Severity</div>
            <div class="report-value">{prediction['severity_class'].capitalize()}</div>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""<div class="report-card">
            <div class="report-label">PHQ-9 Estimate</div>
            <div class="report-value">{prediction['phq9_estimate']}<span style="font-size:0.9rem;color:#5a9a7a"> / 27</span></div>
        </div>""", unsafe_allow_html=True)

    action = prediction["clinical_action"]
    st.markdown(f"""
    <div style="background:#243040;border:1px solid #2e4a3e;
                padding:1rem 1.2rem;border-radius:12px;margin:0.8rem 0;">
        <span style="color:#5a9a7a;font-size:0.78rem;
                     text-transform:uppercase;letter-spacing:0.08em;">
            Recommended next step
        </span><br>
        <span style="color:#c8d8c8;font-size:1rem;">{action}</span>
    </div>
    """, unsafe_allow_html=True)

    m = report["modality_explanation"]
    st.markdown(f"""
    <div class="report-card">
        <div class="report-label">What Mira noticed most</div>
        <div style="color:#c8d8c8;font-size:0.95rem;line-height:1.7;margin-top:0.4rem;">
            {m['interpretation']}
        </div>
    </div>
    """, unsafe_allow_html=True)

    if report["acoustic_flags"]:
        st.markdown(
            '<p style="color:#a8d4b8;font-weight:500;'
            'margin-top:1rem;">Voice patterns observed</p>',
            unsafe_allow_html=True
        )
        for f in report["acoustic_flags"]:
            st.warning(f"**{f['feature']}** — {f['clinical_note']}")

    lex = report["lexical_analysis"]
    if lex and lex.get("flags"):
        st.markdown(
            '<p style="color:#a8d4b8;font-weight:500;'
            'margin-top:1rem;">Language patterns observed</p>',
            unsafe_allow_html=True
        )
        for flag in lex["flags"]:
            st.info(f"**{flag['category']}** — {flag['clinical_note']}")

    with st.expander("📋 Conversation journey"):
        for t in report["dialogue_audit"]:
            icon = ("🔴" if t.get("clinical_flag") and "HIGH" in
                    str(t["clinical_flag"]) else
                    "🟡" if t.get("clinical_flag") else "🟢")
            st.markdown(
                f"{icon} **Turn {t['turn']}** — {t['domain']} domain "
                f"(severity {t['severity_at_turn']:.2f})"
            )
            if t.get("clinical_flag"):
                st.caption(f"↳ {t['clinical_flag']}")

    st.markdown("""
    <div style="text-align:center;padding:2rem 0 1rem;
                color:#4a7a5a;font-size:0.82rem;line-height:1.8;">
        This is a research screening tool and does not replace professional diagnosis.<br>
        If you are in distress, please reach out to a mental health professional<br>
        or contact a crisis helpline in your region.
    </div>
    """, unsafe_allow_html=True)

    if st.button("🔄  Start a new session"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()