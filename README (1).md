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

## Ask Mani (LLM)
Sidebar -> "Ask Mani (LLM)". Google Gemini (free tier) answers manager questions and writes the morning briefing.
- The numbers come from Mani AI (our neural network). The LLM only explains them in plain words and is told to answer only from that data.
- Free key: https://aistudio.google.com/apikey -> Create API key.
- Never put the key in GitHub. On Streamlit Cloud: app -> Settings -> Secrets, add:
  GEMINI_API_KEY = "your-key"
- On your computer: create `.streamlit/secrets.toml` with the same line (it is git-ignored).
