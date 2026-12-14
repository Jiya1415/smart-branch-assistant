"""Smart Branch Assistant: Predict -> Explain -> Act -> Prove.  Run: streamlit run app.py"""
import heapq, random
from datetime import date, timedelta
import pandas as pd
import streamlit as st
from ai_model import Forecaster, evaluate

st.set_page_config(page_title="Smart Branch Assistant", layout="wide")

# The full BranchPulse frontend (cute faces, Mani the cat, AI early warning, confetti) lives in BranchPulse.html
import streamlit.components.v1 as components
from pathlib import Path
view = st.sidebar.radio("View", ["BranchPulse (full app)", "Ask Mani (LLM)", "Classic dashboard"])
if view.startswith("BranchPulse"):
    st.markdown("""<style>
    .block-container, [data-testid="stMainBlockContainer"]{padding:2.6rem 0 0 0 !important; max-width:100% !important}
    iframe{height:calc(100vh - 2.6rem) !important; width:100% !important; border:0}
    </style>""", unsafe_allow_html=True)
    fit = """<script>
    function fit(){try{var f=window.frameElement; f.style.height=(window.parent.innerHeight-8)+'px'; f.style.width='100%';}catch(e){}}
    fit(); try{window.parent.addEventListener('resize',fit)}catch(e){} setTimeout(fit,300); setTimeout(fit,1200);
    </script>"""
    components.html(Path(__file__).with_name("BranchPulse.html").read_text(encoding="utf-8") + fit, height=900, scrolling=True)
    st.stop()
DESKS = ["Cash", "Service", "Loan"]
LIMIT = 10   # an hour is a bottleneck if average wait is above this many minutes

@st.cache_data
def load():
    v = pd.read_csv("visits.csv")
    v["hour"] = v.arrival_time.str[:2].astype(int)
    return v, pd.read_csv("staff_roster.csv")

visits, roster = load()
if view.startswith("Ask"):
    import ask_mani
    ask_mani.render(visits, roster)
    st.stop()

def is_open(d):
    return not (d.weekday() == 6 or (d.weekday() == 5 and (d.day - 1) // 7 in (1, 3)))

# ---------- 1. PREDICT: learn from similar past days ----------
def similar_days(history, d):
    salary = "Yes" if d.day <= 5 else "No"
    same = history[(history.salary_week == salary) & (history.day == d.strftime("%A"))]
    if same.date.nunique() < 3:                      # too few examples: use any day of that type
        same = history[history.salary_week == salary]
    return same

def forecast(history, d):
    same = similar_days(history, d)
    return same.groupby(["hour", "desk"]).size() / same.date.nunique()

# ---------- queue simulation ----------
def simulate(fc, staff, history, redirect=0.0, runs=30):
    """Average wait per hour and desk. staff = {desk: people}, redirect = share of digital work moved to app/kiosk."""
    out = []
    for run in range(runs):
        rng = random.Random(run)                     # same random days for every option = fair comparison
        for desk in DESKS:
            rows = history[history.desk == desk]
            times = list(zip(rows.service_minutes, rows.could_be_digital))
            arrivals = []
            for hour in range(10, 17):
                n = fc.get((hour, desk), 0)
                n = int(n) + (rng.random() < n % 1)
                for _ in range(n):
                    t = (hour - 10) * 60 + rng.uniform(0, 59)
                    mins, digital = rng.choice(times)
                    moved = rng.random() < redirect
                    if not (digital == "Yes" and moved):
                        arrivals.append((t, mins, hour))
            free = [0.0] * staff[desk]
            for t, mins, hour in sorted(arrivals):
                start = max(t, heapq.heappop(free))
                heapq.heappush(free, start + mins)
                out.append((hour, desk, start - t))
    return pd.DataFrame(out, columns=["hour", "desk", "wait"])

def score(result):
    """Customers per day who wait longer than the limit."""
    return (result.wait > LIMIT).sum() / 30

# ---------- 3. ACT: try every simple fix, keep the best ----------
def options(staff):
    for a in DESKS:
        for b in DESKS:
            if a != b and staff[a] > 1:
                yield (f"Move 1 person from {a} desk to {b} desk", {**staff, a: staff[a] - 1, b: staff[b] + 1}, 0.0)
    yield ("Send half of passbook and card/app requests to kiosk or app", staff, 0.5)
    for a in DESKS:
        yield (f"Borrow 1 extra person for {a} desk", {**staff, a: staff[a] + 1}, 0.0)

# ---------- screen ----------
st.title("Smart Branch Assistant")
st.caption("Demo on sample data. No real customer information.")

last = date.fromisoformat(visits.date.max())
upcoming = [d for d in (last + timedelta(days=i) for i in range(2, 40)) if is_open(d)]
c1, c2, c3 = st.columns(3)
branch = c1.selectbox("Branch", sorted(visits.branch.unique()))
day = c2.selectbox("Day to plan", upcoming, format_func=lambda d: d.strftime("%a %d %b %Y"),
                   index=next(i for i, d in enumerate(upcoming) if d.day <= 5))
on_leave = c3.selectbox("Anyone on leave?", ["Nobody"] + [f"1 from {x} desk" for x in DESKS])

history = visits[visits.branch == branch]
planned = roster[roster.branch == branch].groupby("desk").planned_staff.max().to_dict()
staff = dict(planned)
if on_leave != "Nobody":
    desk = on_leave.split()[2]
    staff[desk] = max(1, staff[desk] - 1)
    if planned[desk] == 1:
        st.warning(f"The {desk} desk has only 1 person, so someone must cover this leave.")

fc = forecast(history, day)
base = simulate(fc, staff, history)
hourly = fc.groupby("hour").sum()
peak = int(hourly.idxmax())
normal = history.groupby("date").size().median()

st.header("1. What to expect")
m1, m2, m3 = st.columns(3)
m1.metric("Expected customers", f"{hourly.sum():.0f}", f"{hourly.sum() / normal - 1:+.0%} vs a typical day", "off")
m2.metric("Busiest hour", f"{peak}:00 to {peak + 1}:00")
m3.metric(f"Customers waiting over {LIMIT} min", f"{score(base):.0f}")
st.bar_chart(pd.DataFrame({"Customers": hourly.values}, index=[f"{h}:00" for h in hourly.index]))

st.header("2. Why")
reasons = []
if day.day <= 5: reasons.append("It is salary week (1st to 5th), when visits are much higher.")
if day.weekday() == 0: reasons.append("It is a Monday, after the weekend.")
if on_leave != "Nobody": reasons.append(f"One person from the {on_leave.split()[2]} desk is on leave.")
waits = base.groupby(["desk", "hour"]).wait.mean()
worst_desk, worst_hour = waits.idxmax()
if waits.max() > LIMIT:
    reasons.append(f"The {worst_desk} desk is the bottleneck: about {waits.max():.0f} minutes wait around {worst_hour}:00.")
for r in reasons or ["A normal day. No special pressure expected."]:
    st.write("- " + r)
st.write("**Average wait in minutes, by desk and hour**")
st.dataframe(waits.unstack().round(0).rename(columns=lambda h: f"{h}:00"), width="stretch")

st.header("3. Recommended action")
tried = [(score(simulate(fc, s, history, r)), name, s, r) for name, s, r in options(staff)]
# prefer fixes that need no extra person, unless borrowing is clearly better
free_fixes = [t for t in tried if not t[1].startswith("Borrow")]
best = min(free_fixes, key=lambda t: t[0])
borrow = min((t for t in tried if t[1].startswith("Borrow")), key=lambda t: t[0])
if borrow[0] < best[0] * 0.6:
    best = borrow
now = score(base)
key = f"{branch}-{day}-{on_leave}"
if now < 3:
    st.success("No change needed for this day.")
elif best[0] > now * 0.9:
    st.info("No simple fix helps much. Consider offering appointment slots outside the busy hour.")
else:
    st.info(f"**{best[1]}.** Customers waiting over {LIMIT} minutes: {now:.0f} → {best[0]:.0f}.")
    if st.button("Approve this action"):
        st.session_state[key] = best[1]
    if st.session_state.get(key) == best[1]:
        st.success(f"Approved. Task for the {day:%d %b} morning briefing: {best[1]}.")

st.header("4. Prove it: what-if simulator")
cols = st.columns(4)
trial = {d: cols[i].slider(f"{d} desk staff", 1, 8, staff[d], key=f"{key}-{d}") for i, d in enumerate(DESKS)}
moved = cols[3].slider("Digital requests moved to app/kiosk (%)", 0, 100, 0, step=10, key=f"{key}-m")
after = simulate(fc, trial, history, moved / 100)
a, b = st.columns(2)
a.metric("Average wait (min)", f"{after.wait.mean():.1f}", f"{after.wait.mean() - base.wait.mean():+.1f}", "inverse")
b.metric(f"Customers waiting over {LIMIT} min", f"{score(after):.0f}", f"{score(after) - now:+.0f}", "inverse")

# ---------- 5. All branches: where is the pressure, where can customers go? ----------
st.header("5. All branches on this day")
rows = []
for name in sorted(visits.branch.unique()):
    h = visits[visits.branch == name]
    s = staff if name == branch else roster[roster.branch == name].groupby("desk").planned_staff.max().to_dict()
    f = forecast(h, day)
    late, total = score(simulate(f, s, h)), f.sum()
    rows.append({"Branch": name, "Expected customers": round(total), "Waiting over 10 min": round(late),
                 "Share waiting": late / total})
table = pd.DataFrame(rows).sort_values("Share waiting")
table["Status"] = table["Share waiting"].map(lambda x: "High" if x > 0.15 else "Medium" if x > 0.05 else "Low")
st.dataframe(table.drop(columns="Share waiting"), hide_index=True, width="stretch")
calmest = table.iloc[0].Branch
if calmest != branch:
    st.write(f"**Redirection tip:** for non-urgent work, tell customers that {calmest} is expected to be less crowded.")
else:
    st.write("**Redirection tip:** this is the calmest branch on this day, so keep customers here.")

# ---------- 6. Appointments: move loan and investment visits out of the rush ----------
st.header("6. Appointment planner (Loan and Investment)")
loan = pd.Series({h: fc.get((h, "Loan"), 0.0) for h in range(10, 17)})
busy, quiet = int(loan.idxmax()), loan.sort_values().index[:3]
share = st.slider(f"Loan desk customers at {busy}:00 who accept a later slot (%)", 0, 100, 50, step=10)
shifted = fc.copy()
move = loan[busy] * share / 100
shifted[(busy, "Loan")] = loan[busy] - move
for h in quiet:
    shifted[(h, "Loan")] = loan[h] + move / 3
loan_wait = lambda r: r[r.desk == "Loan"].wait.mean()
before, later = loan_wait(base), loan_wait(simulate(shifted, staff, history))
st.metric("Average Loan desk wait (min)", f"{later:.1f}", f"{later - before:+.1f}", "inverse")
slots = ", ".join(f"{h}:00" for h in sorted(quiet))
st.write(f"Offer these quieter slots: **{slots}**")

# ---------- 7. Customer voice ----------
st.header("7. What customers are saying")
fb = pd.read_csv("feedback.csv")
fb = fb[fb.branch == branch]
summary = fb.groupby("theme").rating.agg(Comments="count", Rating="mean").sort_values("Rating").round(1)
st.dataframe(summary, width="stretch")
st.write(f"**Needs most attention:** {summary.index[0]} (average rating {summary.Rating.iloc[0]} out of 5).")

# ---------- 9. AI early warning: learn from past visits, warn days ahead ----------
st.header("9. 🤖 AI early warning")
st.caption("Mani AI is a small neural network trained on the past visit log. It predicts coming days and warns before the rush.")

@st.cache_resource
def trained_ai(name):
    saved = Path(__file__).with_name("models") / f"{name}.json"      # model trained in Google Colab, if present
    if saved.exists():
        return Forecaster.load(saved)
    return Forecaster().fit(visits[visits.branch == name])

@st.cache_data
def ai_scores(name):
    return evaluate(visits[visits.branch == name])

ai = trained_ai(branch)
res = ai_scores(branch)
a1, a2, a3 = st.columns(3)
a1.metric("Mani AI average miss", f"{res['Mani AI']:.1f}%", f"tested on last {res['test_days']} days it never saw", "off")
a2.metric("Similar-day average", f"{res['Similar-day average']:.1f}%")
a3.metric("Typical-day guess", f"{res['Typical-day guess']:.1f}%")

w1, w2 = st.columns(2)
ahead = w1.selectbox("Warn me", [3, 7, 14, 30], index=3, format_func=lambda n: f"{n} days ahead")
level_pick = w2.selectbox("Alert me for", ["Medium and High pressure", "High pressure only"])
today = last + timedelta(days=1)
rows = []
for d in upcoming:
    n = (d - today).days
    if n > ahead:
        break
    f = ai.vector(d)
    r = simulate(f, planned, history)
    late, total = score(r), f.sum()
    w = r.groupby(["desk", "hour"]).wait.mean()
    wd, wh = w.idxmax()
    share = late / total
    rows.append({"Date": d.strftime("%a %d %b %Y"), "Days ahead": n, "Expected customers": round(total),
                 "Pressure": "High" if share > .15 else "Medium" if share > .05 else "Low",
                 "Worst desk": f"{wd} around {wh}:00 (~{w.max():.0f} min)"})
alerts_df = pd.DataFrame(rows)
if len(alerts_df):
    keep = ["High"] if level_pick.startswith("High") else ["High", "Medium"]
    hits = alerts_df[alerts_df.Pressure.isin(keep)]
    if len(hits):
        first = hits.iloc[0]
        st.warning(f"AI early warning: {first['Pressure']} pressure expected on {first['Date']} "
                   f"({first['Days ahead']} days ahead). {first['Worst desk']}.")
        st.dataframe(hits, hide_index=True, width="stretch")
    else:
        st.success(f"No {level_pick.split()[0].lower()} pressure days expected in the next {ahead} days.")
    st.write("**AI forecast, all coming days**")
    import altair as alt
    st.altair_chart(alt.Chart(alerts_df).mark_bar().encode(
        x=alt.X("Date:N", sort=None, title=None),
        y=alt.Y("Expected customers:Q", scale=alt.Scale(zero=True)),
        color=alt.Color("Pressure:N", scale=alt.Scale(domain=["Low", "Medium", "High"], range=["#34d399", "#ffc247", "#ff6b7a"])),
        tooltip=["Date", "Days ahead", "Expected customers", "Pressure", "Worst desk"]), width="stretch")

# ---------- 8. Morning briefing ----------
st.header("8. Morning briefing")
note = "\n".join([f"{branch} branch, {day:%a %d %b %Y}",
                  f"Expected customers: {hourly.sum():.0f}. Busiest hour: {peak}:00.",
                  "Why: " + (" ".join(reasons) or "Normal day."),
                  f"Approved action: {st.session_state.get(key, 'none yet')}",
                  f"Appointment slots to offer: {slots}"])
st.text(note)
st.download_button("Download briefing", note, file_name="morning_briefing.txt")
