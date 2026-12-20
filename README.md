# Smart Branch Assistant (Predict -> Explain -> Act -> Prove)

## Run it
1. Install Python 3.10 or newer from python.org (on Windows, tick "Add Python to PATH").
2. Unzip this folder and open a terminal inside it.
3. pip install -r requirements.txt
4. python -m streamlit run app.py
The dashboard opens in your browser at http://localhost:8501

## Files
- app.py            : the dashboard (forecast, reasons, recommendation, simulator, AI early warning)
- BranchPulse.html  : the full cute frontend (faces, Mani the cat, AI page). Streamlit shows it by default; pick 'Classic dashboard' in the sidebar for the plain version
- branch_agent.py   : the local AI agent (Ollama + tools) used by Ask Mani
- ask_mani.py       : the Ask Mani chat page (local agent or Gemini)
- ai_model.py       : Mani AI, a small neural network (numpy) trained on visits.csv (can save/load trained models)
- train_in_colab.ipynb : trains Mani AI in Google Colab and exports models/ (the app loads them automatically)
- models/           : trained models from Colab (one JSON per branch). If missing, the app trains on start
- generate_data.py  : creates the sample data
- visits.csv        : sample customer visits (fake, no personal details)
- staff_roster.csv  : sample staff duty list
- feedback.csv      : sample customer comments (fake)

## How it works (say this in the demo)
- Learn (AI): Mani AI is a small neural network trained on the past visit log. It learns weekday, salary-week and month-end effects, then predicts every desk and hour for coming days and raises an alert days ahead. On the last 31 days it never saw, its average miss was about 5.2% (similar-day average 5.4%, flat guess 15.1%).
- Predict: average of similar past days (same weekday, salary week or not).
- Explain: salary week, Monday, staff leave and the desk with the longest wait.
- Act: tries moving staff, borrowing one person and moving digital work to app/kiosk.
- Prove: a queue simulation shows waiting time before and after.

## Be honest about these
- All data is synthetic, so results do not show real bank performance.
- Forecast error was about 5-6% on the last 24 working days of the sample data.
- Moving staff between desks assumes they are trained for both.
- Holidays are not handled; customer profiles are not used yet. Appointments are a what-if planner, not a booking system.

## Train in Google Colab
1. Open https://colab.research.google.com -> File -> Upload notebook -> pick `train_in_colab.ipynb`.
2. Runtime -> Run all. Upload this project's zip when asked.
3. It shows the test accuracy, plots, and a 14-day rush forecast, then downloads `models.zip`.
4. Unzip `models.zip` here so you have `models/Lakeview.json`, etc.

## Push to GitHub
```
git init
git add .
git commit -m "Smart Branch Assistant with Mani AI"
git branch -M main
git remote add origin https://github.com/<your-username>/SmartBranchAssistant.git
git push -u origin main
```
(Create the empty repo first on github.com -> New repository. Do not add a README there.)

## Deploy (free) on Streamlit Community Cloud
1. Go to https://share.streamlit.io and sign in with GitHub.
2. New app -> choose your repo, branch `main`, main file `app.py` -> Deploy.
3. You get a public link to share with the judges.

## Ask Mani (AI agent)
Sidebar -> "Ask Mani (LLM)". Two engines, switch at the top of the page:

### 1. Local agent (Ollama) - default, no API key
- Ollama runs the LLM on your own computer. `branch_agent.py` gives it tools, so it looks up real numbers instead of guessing:
  `get_forecast` (Mani AI), `compare_branches`, `get_history_stats`, `get_staffing`, `get_feedback`, `recommend_action` (runs the queue simulation).
- The numbers come from Mani AI and the CSV data. The LLM only chooses tools and explains the results in plain words. A human manager decides.
- One-time setup:
  1. Install Ollama from https://ollama.com (Windows installer) and open it (llama icon in the system tray).
  2. `ollama pull qwen2.5:7b`   (about 4.7 GB; any model with tool support works, e.g. llama3.1:8b)
  3. `python -m pip install -r requirements.txt`
  4. `python -m streamlit run app.py` -> Ask Mani. The first answer is slow while the model loads; on a CPU expect 20-60 seconds per answer.
- Test the agent without Streamlit:  `python branch_agent.py "Which days need extra staff at Lakeview?"`
- Settings (optional environment variables): `OLLAMA_MODEL` (default qwen2.5:7b), `OLLAMA_URL` (default http://localhost:11434, point it at another PC/server running Ollama).
- Streamlit Community Cloud cannot reach Ollama on your laptop. For the public demo link, use the Gemini engine, or run Ollama on a server and set OLLAMA_URL in Secrets.

### 2. Gemini API (optional)
Google Gemini (free tier) answers from a data summary and writes the morning briefing.
- Free key: https://aistudio.google.com/apikey -> Create API key.
- Never put the key in GitHub. On Streamlit Cloud: app -> Settings -> Secrets, add:
  GEMINI_API_KEY = "your-key"
- On your computer: create `.streamlit/secrets.toml` with the same line (it is git-ignored).
