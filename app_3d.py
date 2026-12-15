import joblib
import pandas as pd
import streamlit as st

# Reuse the lab's own paths and training function (safe: guarded by __main__).
from task1_deployment import DATA_FILE, MODEL_FILE, train_model

st.set_page_config(page_title="Bank Subscription Predictor", page_icon="🏦", layout="centered")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;800&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Poppins', sans-serif; }

/* Animated gradient background with floating 3D orbs */
.stApp {
  background: linear-gradient(135deg, #1b1042 0%, #3a1c71 45%, #d76d77 100%);
  background-attachment: fixed;
}
.stApp::before, .stApp::after {
  content: ""; position: fixed; border-radius: 50%; z-index: 0; pointer-events: none;
  animation: float 7s ease-in-out infinite;
}
.stApp::before {
  width: 230px; height: 230px; top: 8%; left: 6%;
  background: radial-gradient(circle at 30% 30%, #ffd1ff, #a855f7 55%, #3b0764);
  box-shadow: 0 30px 60px rgba(0,0,0,.45);
}
.stApp::after {
  width: 170px; height: 170px; bottom: 10%; right: 7%; animation-delay: -3s;
  background: radial-gradient(circle at 30% 30%, #fff1c9, #fb7185 55%, #7f1d1d);
  box-shadow: 0 30px 60px rgba(0,0,0,.45);
}
@keyframes float { 0%,100% { transform: translateY(0) } 50% { transform: translateY(-28px) } }

header[data-testid="stHeader"] { background: transparent; }

/* The 3D glass card */
[data-testid="stMainBlockContainer"] {
  position: relative; z-index: 2; max-width: 560px; margin-top: 2.5rem;
  padding: 2.4rem 2.2rem 2.6rem !important;
  background: rgba(255,255,255,.12);
  backdrop-filter: blur(18px); -webkit-backdrop-filter: blur(18px);
  border: 1px solid rgba(255,255,255,.35); border-radius: 28px;
  transform: perspective(1100px) rotateX(3deg) rotateY(-4deg);
  transition: transform .5s ease;
  box-shadow: 0 2px 0 rgba(255,255,255,.4) inset,
              0 25px 50px rgba(0,0,0,.35), 0 60px 90px rgba(20,0,60,.45);
}
[data-testid="stMainBlockContainer"]:hover { transform: perspective(1100px) rotateX(0) rotateY(0) translateY(-4px); }

.title3d {
  text-align: center; font-size: 2.1rem; font-weight: 800; color: #fff !important; margin: 0; padding: 0;
  text-shadow: 0 1px 0 #c4b5fd, 0 2px 0 #a78bfa, 0 3px 0 #8b5cf6, 0 4px 0 #7c3aed,
               0 10px 18px rgba(0,0,0,.45);
}
.sub { text-align: center; color: #f3e8ff; margin: .3rem 0 1.4rem; font-size: .95rem; }

/* Inputs */
[data-testid="stNumberInput"] label p { color: #fff !important; font-weight: 600; }
[data-testid="stNumberInput"] > div > div {
  background: rgba(255,255,255,.92); border-radius: 14px;
  box-shadow: 0 5px 0 rgba(0,0,0,.18), 0 12px 20px rgba(0,0,0,.25);
}
[data-testid="stNumberInput"] input { color: #3b0764 !important; font-weight: 600; }

/* Pushable 3D button */
[data-testid="stElementContainer"]:has(.stButton) { width: 100% !important; }
.stButton { margin-top: 1rem; width: 100%; display: flex; justify-content: center; }
[data-testid="stToolbar"], .stDeployButton { display: none !important; }
.stButton > button {
  background: linear-gradient(180deg, #ff8fb1, #f43f5e); color: #fff; border: none;
  padding: .75rem 2.6rem; font-size: 1.05rem; font-weight: 700; border-radius: 16px;
  box-shadow: 0 7px 0 #9f1239, 0 16px 24px rgba(0,0,0,.4);
  transition: transform .12s, box-shadow .12s;
}
.stButton > button:hover { color: #fff; transform: translateY(-2px); box-shadow: 0 9px 0 #9f1239, 0 20px 28px rgba(0,0,0,.4); }
.stButton > button:active { transform: translateY(6px); box-shadow: 0 1px 0 #9f1239, 0 4px 8px rgba(0,0,0,.4); }

/* Result card */
.result {
  margin-top: 1.6rem; padding: 1.4rem; border-radius: 22px; text-align: center; color: #fff;
  background: linear-gradient(145deg, rgba(255,255,255,.22), rgba(255,255,255,.06));
  border: 1px solid rgba(255,255,255,.35);
  box-shadow: 0 18px 35px rgba(0,0,0,.35); animation: pop .6s ease;
}
@keyframes pop { from { transform: scale(.85) translateY(20px); opacity: 0 } to { transform: none; opacity: 1 } }
.ring {
  width: 150px; height: 150px; border-radius: 50%; margin: 0 auto 1rem; display: grid; place-items: center;
  box-shadow: 0 14px 28px rgba(0,0,0,.4), inset 0 0 0 1px rgba(255,255,255,.3);
}
.ring span {
  width: 112px; height: 112px; border-radius: 50%; display: grid; place-items: center;
  background: #2a1260; font-size: 1.55rem; font-weight: 800;
  box-shadow: inset 0 6px 14px rgba(0,0,0,.5);
}
.badge { display: inline-block; padding: .35rem 1.2rem; border-radius: 999px; font-weight: 700; font-size: 1.05rem; }
.yes { background: #22c55e; box-shadow: 0 5px 0 #166534; }
.no  { background: #fb7185; box-shadow: 0 5px 0 #9f1239; }
.small { margin-top: .9rem; color: #f3e8ff; font-size: .9rem; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)
st.markdown('<h1 class="title3d">🏦 Bank Subscription Predictor</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub">Enter the customer’s age and account balance.</p>', unsafe_allow_html=True)

# Train only if the saved model is missing (same logic as the lab app).
if not MODEL_FILE.exists():
    if not DATA_FILE.exists():
        st.error("Place bank.csv beside your Python file, then rerun.")
        st.stop()
    train_model()

model = joblib.load(MODEL_FILE)

age = st.number_input("Age", min_value=18, max_value=100, value=35)
balance = st.number_input("Balance (EUR)", value=1000, step=100)

if st.button("✨ Predict"):
    customer = pd.DataFrame({"age": [age], "balance": [balance]})
    prediction = model.predict(customer)[0]
    probability = model.predict_proba(customer)[0][1]
    pct = probability * 100
    color = "#22c55e" if prediction == 1 else "#fb7185"
    badge = ('<span class="badge yes">Prediction: Yes</span>' if prediction == 1
             else '<span class="badge no">Prediction: No</span>')
    st.markdown(
        f'<div class="result">'
        f'<div class="ring" style="background: conic-gradient({color} {pct:.2f}%, rgba(255,255,255,.2) 0);">'
        f'<span>{pct:.2f}%</span></div>'
        f'{badge}'
        f'<div class="small">Probability of subscription (Yes): {probability:.2%}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
