"""Mani Agent: a LOCAL AI agent (Ollama) that answers branch-manager questions by calling tools.

How it works
  Ollama  = the engine that runs the language model on this computer (no API key, no internet needed)
  Tools   = small Python functions that read the bank data and call Mani AI (the neural network)
  Agent   = the loop: the LLM picks a tool -> we run it -> the LLM reads the result -> final answer

The numbers always come from Mani AI / the CSV data. The LLM only chooses tools and explains the results.
This file has NO Streamlit code, so it can also be tested or reused anywhere:
    python branch_agent.py "Which days need extra staff at Lakeview?"
"""
import heapq
import json
import os
import random
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from ai_model import Forecaster

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
# Ollama Cloud (hosted by Ollama, works even when your laptop is off):
#   OLLAMA_URL = "https://ollama.com"   and   OLLAMA_API_KEY = "your key"   (put both in Streamlit Secrets)
OLLAMA_API_KEY = os.environ.get("OLLAMA_API_KEY", "")
HEADERS = {"Authorization": f"Bearer {OLLAMA_API_KEY}"} if OLLAMA_API_KEY else {}
IS_CLOUD = "ollama.com" in OLLAMA_URL
NUM_CTX = 4096
# 0 = run on the CPU only (safe for small laptop GPUs like the NVIDIA MX450, which fail with "CUDA error").
# If you have a strong GPU, set the environment variable OLLAMA_NUM_GPU=99 to use it.
NUM_GPU = int(os.environ.get("OLLAMA_NUM_GPU", "0"))
MAX_STEPS = 5
DESKS = ["Cash", "Service", "Loan"]
LIMIT = 10                      # minutes: an hour is a bottleneck above this average wait
HERE = Path(__file__).parent

_MODELS = {}                    # trained Mani AI per branch (small, trains in about a second)
_INFO = {}                      # (branch, date) -> forecast + simulated pressure
_SCAN = {}                      # branch -> alert-scan text


# ----------------------------------------------------------------------------- small helpers
def is_open(d):
    """Closed on Sundays and the 2nd and 4th Saturday (same rule as app.py)."""
    return not (d.weekday() == 6 or (d.weekday() == 5 and (d.day - 1) // 7 in (1, 3)))


def mani_model(name, visits):
    if name not in _MODELS:
        saved = HERE / "models" / f"{name}.json"
        if saved.exists() and hasattr(Forecaster, "load"):
            _MODELS[name] = Forecaster.load(saved)
        else:
            _MODELS[name] = Forecaster().fit(visits[visits.branch == name])
    return _MODELS[name]


def simulate(fc, staff, history, redirect=0.0, runs=10):
    """Queue simulation (same logic as app.py, fewer runs so the agent answers faster)."""
    out = []
    for run in range(runs):
        rng = random.Random(run)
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
    df = pd.DataFrame(out, columns=["hour", "desk", "wait"])
    df.attrs["runs"] = runs
    return df


def late_per_day(result):
    return (result.wait > LIMIT).sum() / result.attrs.get("runs", 10)


def fix_options(staff):
    for a in DESKS:
        for b in DESKS:
            if a != b and staff[a] > 1:
                yield (f"Move 1 person from {a} desk to {b} desk", {**staff, a: staff[a] - 1, b: staff[b] + 1}, 0.0)
    yield ("Send half of passbook and card/app requests to kiosk or app", staff, 0.5)
    for a in DESKS:
        yield (f"Borrow 1 extra person for {a} desk", {**staff, a: staff[a] + 1}, 0.0)


# ----------------------------------------------------------------------------- the tools
class BranchTools:
    """All tools share the same data. `branch` is the branch the manager selected on screen."""

    def __init__(self, visits, roster, feedback, branch):
        self.visits, self.roster, self.feedback, self.branch = visits, roster, feedback, branch
        self.branches = sorted(visits.branch.unique())

    # -- utilities
    def _branch(self, name):
        if not name:
            return self.branch
        for b in self.branches:
            if str(name).strip().lower() == b.lower():
                return b
        return None

    def _bad_branch(self, name):
        return f"Error: unknown branch '{name}'. Valid branches: {', '.join(self.branches)}."

    def _staff(self, b):
        return self.roster[self.roster.branch == b].groupby("desk").planned_staff.max().to_dict()

    def _last(self, b):
        return date.fromisoformat(self.visits[self.visits.branch == b].date.max())

    def _typical(self, b):
        return self.visits[self.visits.branch == b].groupby("date").size().median()

    @staticmethod
    def _date(text):
        text = str(text).strip()
        for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%d %b %Y", "%d %B %Y", "%a %d %b %Y"):
            try:
                return datetime.strptime(text, fmt).date()
            except ValueError:
                pass
        return None

    def context_line(self):
        last = self._last(self.branch)
        return (f"Data covers {self.visits.date.min()} to {last}. 'Today' for planning is {last + timedelta(days=1):%A %d %B %Y}. "
                f"Branches: {', '.join(self.branches)}. Selected branch: {self.branch}.")

    # -- shared: forecast + queue simulation for one day (cached)
    def _open_days(self, b, n, span=90):
        last, out, i = self._last(b), [], 0
        while len(out) < n and i < span:
            i += 1
            d = last + timedelta(days=i)
            if is_open(d):
                out.append(d)
        return out

    def _day_info(self, b, d):
        if (b, d) in _INFO:
            return _INFO[(b, d)]
        h, staff, typical = self.visits[self.visits.branch == b], self._staff(b), self._typical(b)
        v = mani_model(b, self.visits).vector(d)
        ph = int(v.groupby("hour").sum().idxmax())
        per = {k: v[(ph, k)] / max(1, staff.get(k, 1)) for k in DESKS if (ph, k) in v.index}
        wd = max(per, key=per.get)
        res = simulate(v, staff, h, runs=6)
        total, late = float(v.sum()), late_per_day(res)
        share = late / total if total else 0
        waits = res.groupby(["desk", "hour"]).wait.mean()
        (wdesk, whour), wmax = waits.idxmax(), float(waits.max())
        info = {"total": total, "typical": typical, "pct": total / typical - 1, "peak": ph, "busy_desk": wd,
                "load": per[wd], "late": late, "pressure": "High" if share > .15 else "Medium" if share > .05 else "Low",
                "worst": f"{wdesk} desk around {whour}:00 (~{wmax:.0f} min wait)"}
        _INFO[(b, d)] = info
        return info

    def alert_scan(self, b=None, span=30):
        """All Medium/High pressure days in the next ~30 days (same rules as the app's AI early warning)."""
        b = b or self.branch
        if b in _SCAN:
            return _SCAN[b]
        hi, med = [], []
        last = self._last(b)
        for i in range(1, span + 1):
            d = last + timedelta(days=i)
            if not is_open(d):
                continue
            x = self._day_info(b, d)
            if x["pressure"] != "Low":
                item = (f"{d:%a %Y-%m-%d} ({x['total']:.0f} customers, {x['pct']:+.0%} vs typical, "
                        f"about {x['late']:.0f} wait over {LIMIT} min, worst: {x['worst']})")
                (hi if x["pressure"] == "High" else med).append(item)
        text = (f"ALERT SCAN for {b}, next {span} days (Mani AI forecast + queue simulation with planned staff): "
                f"High pressure days: {'; '.join(hi) or 'none'}. Medium pressure days: {'; '.join(med) or 'none'}. "
                f"All other days are Low pressure and need no extra staff.")
        _SCAN[b] = text
        return text

    # -- tool 1
    def get_forecast(self, days=7, branch=None):
        b = self._branch(branch)
        if not b:
            return self._bad_branch(branch)
        try:
            days = max(1, min(int(days), 21))
        except (TypeError, ValueError):
            days = 7
        staff, typical = self._staff(b), self._typical(b)
        lines = [f"Mani AI forecast for {b} (typical day = {typical:.0f} customers; planned staff {staff}). "
                 f"Pressure: High/Medium/Low = share of customers waiting over {LIMIT} min. Only Medium/High days need action."]
        for d in self._open_days(b, days):
            x = self._day_info(b, d)
            extra = f", worst: {x['worst']}" if x["pressure"] != "Low" else ""
            lines.append(f"- {d:%a %Y-%m-%d}: {x['total']:.0f} customers ({x['pct']:+.0%} vs typical), pressure {x['pressure']}, "
                         f"busiest hour {x['peak']}:00, {x['busy_desk']} desk busiest{extra}"
                         f"{', salary week' if d.day <= 5 else ''}")
        lines.append(self.alert_scan(b))
        return "\n".join(lines)

    # -- tool 2
    def compare_branches(self, date_text):
        d = self._date(date_text)
        if not d:
            return "Error: give the date as YYYY-MM-DD, for example 2026-12-14."
        if not is_open(d):
            return f"The bank is closed on {d:%A %Y-%m-%d} (Sundays and the 2nd and 4th Saturday)."
        rows = []
        for b in self.branches:
            x = self._day_info(b, d)
            rows.append(((x["late"] / max(x["total"], 1)), b,
                         f"- {b}: {x['total']:.0f} customers ({x['pct']:+.0%} vs typical), pressure {x['pressure']} "
                         f"(about {x['late']:.0f} wait over {LIMIT} min), busiest hour {x['peak']}:00"))
        rows.sort()
        return "\n".join([f"Mani AI forecast for every branch on {d:%a %Y-%m-%d} (calmest first):"] + [r[2] for r in rows] +
                         [f"Calmest branch: {rows[0][1]}. Most pressure: {rows[-1][1]}."])

    # -- tool 3
    def get_staffing(self, branch=None):
        b = self._branch(branch)
        if not b:
            return self._bad_branch(branch)
        r = self.roster[self.roster.branch == b]
        planned = r.groupby("desk").planned_staff.max().to_dict()
        gap = (r.planned_staff - r.present_staff).clip(lower=0)
        absent = r.assign(gap=gap).groupby("desk").gap.mean().round(2).to_dict()
        return (f"{b} planned staff per desk: {planned}. Average people missing per day (leave/absence) by desk: {absent}. "
                f"Desks: Cash = deposits/withdrawals, Service = KYC, passbook, cards; Loan = loans and investments.")

    # -- tool 4
    def get_feedback(self, branch=None):
        b = self._branch(branch)
        if not b:
            return self._bad_branch(branch)
        fb = self.feedback[self.feedback.branch == b]
        if fb.empty:
            return f"No customer feedback for {b}."
        s = fb.groupby("theme").rating.agg(["count", "mean"]).sort_values("mean").round(1)
        lines = [f"Customer feedback for {b} (themes, worst first): " +
                 "; ".join(f"{t}: {int(r['count'])} comments, average {r['mean']}/5" for t, r in s.iterrows())]
        worst = fb.sort_values("rating").drop_duplicates("comment").head(3)
        lines.append("Lowest-rated comments: " + " | ".join(f"\"{c}\" ({r}/5)" for c, r in zip(worst.comment, worst.rating)))
        return "\n".join(lines)

    # -- tool 5
    def get_history_stats(self, branch=None):
        b = self._branch(branch)
        if not b:
            return self._bad_branch(branch)
        h = self.visits[self.visits.branch == b]
        daily = h.groupby("date").size()
        dts = pd.to_datetime(daily.index)
        by_wd = daily.groupby(dts.day_name()).mean().round(0)
        order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
        sal = daily[dts.day <= 5].mean()
        normal = daily[dts.day > 5].mean()
        wait = h.groupby("desk").wait_minutes.mean().round(1).to_dict()
        digital = (h.could_be_digital == "Yes").mean()
        top = h.service.value_counts().head(3)
        return (f"{b} history ({len(daily)} open days): average customers by weekday {{{', '.join(f'{d}: {by_wd[d]:.0f}' for d in order if d in by_wd)}}}. "
                f"Salary week (1st-5th) averages {sal:.0f} customers a day vs {normal:.0f} on other days ({sal / normal - 1:+.0%}). "
                f"Average past wait by desk (minutes): {wait}. {digital:.0%} of visits could have been done on app/kiosk. "
                f"Most common services: {', '.join(f'{k} ({v / len(h):.0%})' for k, v in top.items())}.")

    # -- tool 6
    def recommend_action(self, date_text, on_leave="Nobody", branch=None):
        b = self._branch(branch)
        if not b:
            return self._bad_branch(branch)
        d = self._date(date_text)
        if not d:
            return "Error: give the date as YYYY-MM-DD, for example 2026-12-14."
        if not is_open(d):
            return f"The bank is closed on {d:%A %Y-%m-%d}."
        h = self.visits[self.visits.branch == b]
        staff = dict(self._staff(b))
        leave_desk = next((x for x in DESKS if str(on_leave).lower().startswith(x.lower())), None)
        if leave_desk:
            staff[leave_desk] = max(1, staff[leave_desk] - 1)
        fc = mani_model(b, self.visits).vector(d)
        base = simulate(fc, staff, h)
        now = late_per_day(base)
        waits = base.groupby(["desk", "hour"]).wait.mean()
        (wdesk, whour), wmax = waits.idxmax(), waits.max()
        head = (f"{b} on {d:%a %Y-%m-%d}: Mani AI expects {fc.sum():.0f} customers. Staff used: {staff}"
                f"{' (1 person on leave from ' + leave_desk + ' desk)' if leave_desk else ''}. "
                f"Without changes about {now:.0f} customers wait over {LIMIT} minutes; worst spot is the {wdesk} desk around {whour}:00 "
                f"(~{wmax:.0f} min average wait).")
        if now < 3:
            return head + " No change needed."
        tried = sorted(((late_per_day(simulate(fc, s, h, r)), name) for name, s, r in fix_options(staff)))
        free = [t for t in tried if not t[1].startswith("Borrow")]
        borrow = [t for t in tried if t[1].startswith("Borrow")]
        best = free[0]
        if borrow and borrow[0][0] < best[0] * 0.6:
            best = borrow[0]
        if best[0] > now * 0.9:
            return head + " No simple fix helps much. Consider offering appointment slots outside the busy hour."
        alts = [f"{n} -> {s:.0f}" for s, n in tried if n != best[1]][:2]
        return (head + f" Best fix: {best[1]}. Customers waiting over {LIMIT} min: {now:.0f} -> {best[0]:.0f}. "
                f"Other options tried: {'; '.join(alts)}. (A human manager must approve any change.)")


def _schema(name, desc, props=None, required=None):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props or {}, "required": required or []}}}


_S = {"type": "string"}
_BR = {"type": "string", "description": "Optional branch name. Leave empty for the selected branch."}
SCHEMAS = [
    _schema("get_forecast", "Mani AI forecast for the coming open days of a branch: customers per day, pressure level (Low/Medium/High), "
            "busiest hour and desk, PLUS an alert scan of the next 30 days. Use for questions about coming days, rush days or extra staff.",
            {"days": {"type": "integer", "description": "How many coming open days (1-21), default 7"}, "branch": _BR}),
    _schema("compare_branches", "Forecast for ALL branches on one date: which branch is busiest or calmest.",
            {"date_text": {"type": "string", "description": "Date as YYYY-MM-DD"}}, ["date_text"]),
    _schema("get_staffing", "Planned staff per desk and how often people are absent.", {"branch": _BR}),
    _schema("get_feedback", "Customer feedback themes, ratings and the lowest-rated comments.", {"branch": _BR}),
    _schema("get_history_stats", "Past patterns: busiest weekdays, salary-week effect, past waiting times, digital share. "
            "Use to explain WHY days are busy.", {"branch": _BR}),
    _schema("recommend_action", "Runs the queue simulation for one date and recommends the best fix "
            "(move staff, borrow staff, push work to app/kiosk) with before/after numbers. Takes a few seconds.",
            {"date_text": {"type": "string", "description": "Date as YYYY-MM-DD"},
             "on_leave": {"type": "string", "description": "Desk with one person on leave: Cash, Service, Loan or Nobody"},
             "branch": _BR}, ["date_text"]),
]


def system_prompt(tools):
    return ("You are Mani, a friendly assistant for a bank branch manager. You run locally and can call tools.\n"
            + tools.context_line() + "\n\n"
            "KEY FACTS FROM THE DATA (already checked, you may use them directly):\n"
            + tools.alert_scan() + "\n" + tools.get_history_stats() + "\n\n"
            "Rules:\n"
            "- Use tools to get any other number, date or branch fact. Never guess or invent numbers, dates or reasons.\n"
            "- A day needs extra staff or appointment slots ONLY if its pressure is Medium or High. Low pressure days need nothing, "
            "even if they are a bit above a typical day. If a window has no Medium/High day, say so plainly.\n"
            "- Explain WHY only with reasons found in the data: salary week (1st-5th of the month), Mondays, staff on leave, "
            "the busiest desk and hour. Never invent other reasons.\n"
            "- Tools: get_forecast (coming days + 30-day alert scan), compare_branches, get_history_stats, get_feedback, "
            "get_staffing, recommend_action (best fix for one date).\n"
            "- Dates for tools must be YYYY-MM-DD.\n"
            "- Customer forecasts come from Mani AI, a neural network trained on past visits. You only explain them.\n"
            "- Suggest actions (move staff, offer appointment slots, push digital work to app/kiosk); a human manager decides.\n"
            "- Answer in 3 to 6 short lines or bullets, plain words. All data is synthetic demo data.")


# ----------------------------------------------------------------------------- Ollama + agent loop
def ollama_models():
    """List of installed model names, or None if Ollama is not reachable."""
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", headers=HEADERS, timeout=8)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", []) if "embed" not in m["name"]]
    except Exception:
        return None


def run_agent(tools, history, model=DEFAULT_MODEL):
    """Generator. `history` = [{"role": "user"/"assistant", "content": str}, ...] (last item = new question).

    Yields events:  {"type": "tool", "name", "args"}   a tool is being used
                    {"type": "tool_result", "name", "result"}
                    {"type": "token", "text"}           a piece of the final answer
                    {"type": "error", "message"}
                    {"type": "done"}
    """
    messages = [{"role": "system", "content": system_prompt(tools)}] + [
        {"role": m["role"], "content": m["content"]} for m in history[-8:]
        if m["role"] in ("user", "assistant") and not m.get("error")]
    while messages[1]["role"] != "user":
        messages.pop(1)
    dispatch = {n: getattr(tools, n) for n in
                ("get_forecast", "compare_branches", "get_staffing", "get_feedback", "get_history_stats", "recommend_action")}

    for _ in range(MAX_STEPS):
        payload = {"model": model, "messages": messages, "tools": SCHEMAS, "stream": True,
                   "options": {"num_ctx": NUM_CTX, "temperature": 0.3, **({} if IS_CLOUD else {"num_gpu": NUM_GPU})}}
        content, calls = "", []
        try:
            with requests.post(f"{OLLAMA_URL}/api/chat", json=payload, headers=HEADERS, stream=True, timeout=(10, 900)) as r:
                if r.status_code != 200:
                    try:
                        msg = r.json().get("error", r.text[:200])
                    except Exception:
                        msg = r.text[:200]
                    if "not found" in msg.lower():
                        msg += f"  -> Download it first:  ollama pull {model}"
                    if "tools" in msg.lower():
                        msg += "  -> Pick a model that supports tools, e.g. qwen2.5:7b or llama3.1:8b."
                    yield {"type": "error", "message": msg}
                    return
                for line in r.iter_lines():
                    if not line:
                        continue
                    obj = json.loads(line)
                    if obj.get("error"):
                        yield {"type": "error", "message": obj["error"]}
                        return
                    msg = obj.get("message", {})
                    if msg.get("content"):
                        content += msg["content"]
                        yield {"type": "token", "text": msg["content"]}
                    for tc in msg.get("tool_calls") or []:
                        calls.append({"function": {"name": tc["function"]["name"],
                                                   "arguments": dict(tc["function"].get("arguments") or {})}})
        except requests.exceptions.ConnectionError:
            yield {"type": "error", "message": "Cannot reach Ollama. Open the Ollama app (llama icon in the system tray) and try again."}
            return
        except requests.exceptions.Timeout:
            yield {"type": "error", "message": "Ollama took too long. The first answer is slow while the model loads; try again."}
            return

        messages.append({"role": "assistant", "content": content, **({"tool_calls": calls} if calls else {})})
        if not calls:
            yield {"type": "done"}
            return
        for c in calls:
            name, args = c["function"]["name"], c["function"]["arguments"]
            yield {"type": "tool", "name": name, "args": args}
            fn = dispatch.get(name)
            try:
                result = fn(**args) if fn else f"Error: unknown tool '{name}'."
            except Exception as e:                      # bad arguments from the model, data problems, etc.
                result = f"Error running {name}: {type(e).__name__}: {e}"
            result = str(result)[:5000]
            messages.append({"role": "tool", "content": result, "tool_name": name})
            yield {"type": "tool_result", "name": name, "result": result}
    yield {"type": "token", "text": "\n\n(I used too many steps. Please ask a more specific question.)"}
    yield {"type": "done"}


# ----------------------------------------------------------------------------- command line test
if __name__ == "__main__":
    v = pd.read_csv(HERE / "visits.csv")
    v["hour"] = v.arrival_time.str[:2].astype(int)
    tl = BranchTools(v, pd.read_csv(HERE / "staff_roster.csv"), pd.read_csv(HERE / "feedback.csv"), "Lakeview")
    q = " ".join(sys.argv[1:]) or "Which coming days need extra staff and why?"
    print("Q:", q, "\n")
    for ev in run_agent(tl, [{"role": "user", "content": q}]):
        if ev["type"] == "tool":
            print(f"[tool] {ev['name']}({ev['args']})")
        elif ev["type"] == "token":
            print(ev["text"], end="", flush=True)
        elif ev["type"] == "error":
            print("\nERROR:", ev["message"])
    print()
