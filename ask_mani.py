"""Ask Mani: a chat assistant that answers questions about the branch using the forecast numbers.
The numbers come from Mani AI (our neural network). The LLM only explains them in plain language.

Two engines:
  1. Local agent (default): Ollama runs the LLM on this computer and calls tools (branch_agent.py). No API key.
  2. Gemini API (optional): Google Gemini free tier. Put GEMINI_API_KEY in Streamlit secrets (never in GitHub)."""
import os
import re
from datetime import date, timedelta
from pathlib import Path
import pandas as pd
import requests
import streamlit as st
from ai_model import Forecaster
import branch_agent

MODEL = "gemini-2.5-flash"      # last-resort default; the app normally finds the newest Flash model itself
DESKS = ["Cash", "Service", "Loan"]

SYSTEM = ("You are Mani, a friendly assistant for a bank branch manager. Answer ONLY from the BRANCH DATA below. "
          "The customer forecasts come from Mani AI, a neural network trained on past visits. "
          "If the data does not contain the answer, say so. Keep answers short, plain and practical. "
          "Suggest actions (move staff, offer appointment slots, push digital work to app/kiosk) but a human manager decides. "
          "All data is synthetic demo data.")


def is_open(d):
    return not (d.weekday() == 6 or (d.weekday() == 5 and (d.day - 1) // 7 in (1, 3)))


@st.cache_resource
def _model(name, visits):
    saved = Path(__file__).with_name("models") / f"{name}.json"
    return Forecaster.load(saved) if saved.exists() else Forecaster().fit(visits[visits.branch == name])


def build_context(visits, roster, feedback, branch, days=14):
    h = visits[visits.branch == branch]
    model = _model(branch, h)
    last = date.fromisoformat(h.date.max())
    typical = h.groupby("date").size().median()
    staff = roster[roster.branch == branch].groupby("desk").planned_staff.max().to_dict()
    lines = [f"Branch: {branch}. Typical day: {typical:.0f} customers. Planned staff per desk: {staff}.",
             "Rush rule: more than 25% above a typical day counts as a rush. Salary week = 1st to 5th of the month. Bank closed on Sundays and the 2nd and 4th Saturday.",
             "Mani AI forecast for coming days (customers, busiest hour, busiest desk and its customers per staff member at that hour):"]
    for i in range(1, days + 12):
        d = last + timedelta(days=i)
        if not is_open(d):
            continue
        v = model.vector(d)
        hourly = v.groupby("hour").sum()
        ph = int(hourly.idxmax())
        per = {k: v[(ph, k)] / max(1, staff.get(k, 1)) for k in DESKS if (ph, k) in v.index}
        wd = max(per, key=per.get)
        total = v.sum()
        flag = "RUSH" if total > typical * 1.25 else "normal"
        lines.append(f"- {d:%a %d %b %Y}: {total:.0f} customers ({total / typical - 1:+.0%} vs typical, {flag}), busiest hour {ph}:00, "
                     f"{wd} desk busiest ({per[wd]:.1f} customers per staff member){', salary week' if d.day <= 5 else ''}")
        if len([l for l in lines if l.startswith('- ')]) >= days:
            break
    fb = feedback[feedback.branch == branch]
    if len(fb):
        s = fb.groupby("theme").rating.agg(["count", "mean"]).sort_values("mean").round(1)
        lines.append("Customer feedback themes (comments, average rating out of 5), worst first: " +
                     "; ".join(f"{t} ({r['count']}, {r['mean']})" for t, r in s.iterrows()))
    return "\n".join(lines)


def _secret(name):
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:
        pass
    return os.environ.get(name)


def _key():
    return _secret("GEMINI_API_KEY")


@st.cache_data(ttl=3600, show_spinner=False)
def _available_models(key):
    """Ask Google which models this key can use, newest Flash first (model names change often)."""
    try:
        r = requests.get("https://generativelanguage.googleapis.com/v1beta/models?pageSize=1000",
                         headers={"x-goog-api-key": key}, timeout=15)
        names = []
        for m in r.json().get("models", []):
            n = m["name"].split("/")[-1]
            if "generateContent" in m.get("supportedGenerationMethods", []) and "flash" in n and \
               not any(b in n for b in ("image", "tts", "live", "audio", "embed", "exp", "thinking", "robotics", "computer")):
                names.append(n)
        ver = lambda n: float((re.search(r"gemini-(\d+(?:\.\d+)?)", n) or [0, 0])[1])
        return sorted(names, key=lambda n: (-ver(n), "lite" in n, "preview" in n, n))[:4]
    except Exception:
        return []


def ask(context, history):
    key = _key()
    if not key:
        return None
    msgs = [m for m in history]
    while msgs and msgs[0]["role"] != "user":      # Gemini wants the chat to start with the user
        msgs.pop(0)
    body = {"system_instruction": {"parts": [{"text": SYSTEM + "\n\nBRANCH DATA:\n" + context}]},
            "contents": [{"role": "user" if m["role"] == "user" else "model", "parts": [{"text": m["content"]}]} for m in msgs],
            "generationConfig": {"maxOutputTokens": 600, "temperature": 0.4}}
    models = [m for m in [_secret("GEMINI_MODEL")] + _available_models(key) + [MODEL, "gemini-flash-latest"] if m]
    err = ""
    for model in dict.fromkeys(models):
        b = {**body, "generationConfig": dict(body["generationConfig"])}
        if "2.5" in model:
            b["generationConfig"]["thinkingConfig"] = {"thinkingBudget": 0}   # skip slow "thinking", we only need a short answer
        try:
            r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                              headers={"x-goog-api-key": key, "Content-Type": "application/json"}, json=b, timeout=30)
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError):
            err = "Gemini is slow or busy right now. Please click again in a few seconds."
            continue
        if r.status_code == 200:
            try:
                parts = r.json()["candidates"][0]["content"]["parts"]
                return "".join(p.get("text", "") for p in parts) or "Mani had no answer for that. Try rephrasing."
            except (KeyError, IndexError):
                return "Gemini blocked or returned nothing for that question. Try rephrasing."
        if r.status_code == 429:
            return "Mani is resting: the free Gemini limit was reached. Please try again in a minute."
        try:
            msg = r.json()["error"]["message"]
        except Exception:
            msg = r.text[:200]
        err = f"Google said ({r.status_code}): {msg}"
        if r.status_code not in (400, 404, 500, 503):
            break                      # key or permission problem: other models will not help
    return err


@st.cache_data(ttl=10, show_spinner=False)
def _local_models():
    return branch_agent.ollama_models()          # None if Ollama is not running


def _step_label(ev):
    args = ", ".join(f"{k}={v}" for k, v in ev["args"].items())
    return f"{ev['name']}({args})"


def _local_answer(tools, chat, model):
    """Run the local agent and stream it into the chat. Returns (answer, tool_steps, error_or_None)."""
    with st.chat_message("assistant"):
        steps_box = st.container()
        out = st.empty()
        out.markdown("_Mani is thinking... (the first answer is slower while the model loads)_")
        text, steps, err = "", [], None
        for ev in branch_agent.run_agent(tools, chat, model):
            if ev["type"] == "tool":
                steps.append(_step_label(ev))
                steps_box.caption("🔧 Checking: " + steps[-1])
            elif ev["type"] == "token":
                text += ev["text"]
                out.markdown(text + " ▌")
            elif ev["type"] == "error":
                err = ev["message"]
        if text.strip():
            out.markdown(text)
        else:
            text = "⚠️ " + (err or "Mani had no answer for that. Try rephrasing.")
            out.markdown(text)
    return text, steps, err


def render(visits, roster):
    st.title("🐱 Ask Mani")
    st.caption("Chat with an AI agent that looks up Mani AI's forecast and the branch data. Numbers come from our neural network; the LLM puts them in plain words. Demo data only.")
    feedback = pd.read_csv(Path(__file__).with_name("feedback.csv"))
    c_a, c_b, c_c = st.columns([2, 2, 2])
    branch = c_a.selectbox("Branch", sorted(visits.branch.unique()))
    local = _local_models()
    default_engine = 1 if (local is None and _key()) else 0
    engine = c_b.radio("AI engine", ["Local agent (Ollama)", "Gemini API"], index=default_engine, horizontal=True)
    use_local = engine.startswith("Local")

    model = None
    if use_local:
        if local is None:
            st.error("Ollama is not running. Open the Ollama app (llama icon in the system tray), then click Rerun. "
                     "First time? Install it from ollama.com and run:  ollama pull qwen2.5:7b")
        elif not local:
            st.warning("Ollama is running but has no models. Run:  ollama pull qwen2.5:7b")
        else:
            default = branch_agent.DEFAULT_MODEL
            model = c_c.selectbox("Local model", local, index=local.index(default) if default in local else 0)
            if branch_agent.IS_CLOUD:
                typed = c_c.text_input("Or type a model name", "", placeholder="e.g. gpt-oss:20b").strip()
                model = typed or model
                c_c.caption(f"Using model: {model}")
        tools = branch_agent.BranchTools(visits, roster, feedback, branch)
        with st.expander("What can Mani look up? (agent tools)"):
            st.markdown("- **get_forecast**: Mani AI forecast, rush days, busiest hour and desk\n"
                        "- **compare_branches**: which branch is busiest or calmest on a date\n"
                        "- **get_history_stats**: past patterns (weekday, salary week, waits)\n"
                        "- **get_staffing** and **get_feedback**: roster gaps and customer comments\n"
                        "- **recommend_action**: runs the queue simulation and suggests the best fix")
    else:
        context = build_context(visits, roster, feedback, branch)
        if not _key():
            st.info("LLM is not connected yet. Add GEMINI_API_KEY in Streamlit secrets (see README). Below is the data the LLM would read.")
        with st.expander("Data given to the LLM"):
            st.text(context)

    chat = st.session_state.setdefault(f"chat-{'local' if use_local else 'gemini'}-{branch}", [])
    b1, b2 = st.columns(2)
    quick = None
    if b1.button("📝 Write today's morning briefing"):
        quick = "Write a short morning briefing for the branch manager: the next rush day, why, and the best action."
    if b2.button("⚠️ Which days need extra staff?"):
        quick = "Which coming days need extra staff or appointment slots, and why?"
    for m in chat:
        with st.chat_message(m["role"]):
            for step in m.get("tools", []):
                st.caption("🔧 Checked: " + step)
            st.markdown(m["content"])
    q = st.chat_input("Ask Mani, e.g. Why is the first week of the month busy?") or quick
    if not q:
        return
    chat.append({"role": "user", "content": q})
    st.chat_message("user").write(q)

    if use_local:
        if model is None:
            chat.pop()
            return
        a, steps, err = _local_answer(tools, chat, model)
        if err and a.startswith("⚠️"):
            # Ollama could not answer (no usage left, server off, ...): answer with Gemini instead so the demo never breaks.
            if not _key():
                st.warning("Fallback not possible: GEMINI_API_KEY was not found in Streamlit Secrets.")
            else:
                try:
                    with st.spinner("Ollama is not available right now, so Gemini is answering..."):
                        ok = [m for m in chat if m["role"] in ("user", "assistant") and not m.get("error")]
                        g = ask(build_context(visits, roster, feedback, branch), ok[-8:])
                    if g:
                        a = "_(Ollama is unavailable, so Gemini answered.)_\n\n" + g
                        if not g.startswith(("Google said", "Gemini is slow", "Mani is resting", "Gemini blocked")):
                            err = None
                        steps = []
                        st.chat_message("assistant").write(a)
                except Exception as e:
                    st.warning(f"Gemini fallback failed: {type(e).__name__}: {e}")
        chat.append({"role": "assistant", "content": a, "tools": steps, **({"error": True} if err else {})})
        return

    try:
        with st.spinner("Mani is thinking..."):
            a = ask(context, chat[-8:])
        a = a or "LLM key not set, so I can't chat yet. Add GEMINI_API_KEY in Streamlit secrets."
    except Exception as e:
        a = f"Sorry, the LLM call failed ({type(e).__name__}). Check the API key and try again."
    chat.append({"role": "assistant", "content": a})
    st.chat_message("assistant").write(a)
