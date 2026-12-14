# Smart Branch Assistant (Predict -> Explain -> Act -> Prove)

## Run it
1. Install Python 3.10 or newer from python.org (on Windows, tick "Add Python to PATH").
2. Unzip this folder and open a terminal inside it.
3. pip install -r requirements.txt
4. python -m streamlit run app.py
The dashboard opens in your browser at http://localhost:8501

## Files
- app.py            : the dashboard (forecast, reasons, recommendation, simulator, AI early warning)
- ai_model.py       : Mani AI, a small neural network (numpy) trained on visits.csv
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
