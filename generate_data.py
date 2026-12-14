"""Step 1: create SAMPLE (fake) bank branch data. No real customers."""
import csv, heapq, random
from datetime import date, datetime, timedelta

random.seed(42)

BRANCHES = {"Lakeview": 110, "Market Road": 150, "Tech Park": 85}   # normal visitors per day
# service: (share of visitors, average minutes, desk, can be done on app/kiosk)
SERVICES = {
    "Cash":            (0.34, 4,  "Cash",    False),
    "Passbook/Statement": (0.16, 3, "Service", True),
    "Account/KYC":     (0.22, 12, "Service", False),
    "Card/App help":   (0.14, 7,  "Service", True),
    "Loan":            (0.09, 25, "Loan",    False),
    "Investment":      (0.05, 20, "Loan",    False),
}
HOURS = {10: 16, 11: 22, 12: 19, 13: 11, 14: 12, 15: 14, 16: 6}     # % of the day's visitors
STAFF = {"Lakeview": {"Cash": 1, "Service": 3, "Loan": 2},
         "Market Road": {"Cash": 2, "Service": 4, "Loan": 3},
         "Tech Park": {"Cash": 1, "Service": 2, "Loan": 2}}

def is_open(d):   # closed Sundays and 2nd/4th Saturdays
    return not (d.weekday() == 6 or (d.weekday() == 5 and (d.day - 1) // 7 in (1, 3)))

visits, roster = [], []
d, end = date(2026, 6, 1), date(2026, 12, 12)
while d <= end:
    if is_open(d):
        for branch, base in BRANCHES.items():
            salary = d.day <= 5
            monday = d.weekday() == 0
            total = int(base * (1.45 if salary else 1) * (1.2 if monday else 1) * random.uniform(0.88, 1.12))

            on_duty = {}
            for desk, n in STAFF[branch].items():
                leave = 1 if n > 1 and random.random() < 0.12 else 0
                on_duty[desk] = n - leave
                roster.append([d, branch, desk, n, n - leave])

            arrivals = []
            for _ in range(total):
                hour = random.choices(list(HOURS), weights=list(HOURS.values()))[0]
                arrivals.append(datetime(d.year, d.month, d.day, hour) + timedelta(minutes=random.uniform(0, 59)))
            arrivals.sort()

            # each desk is a queue: the next free staff member serves the next token
            free = {desk: [datetime(d.year, d.month, d.day, 10)] * n for desk, n in on_duty.items()}
            for token, t in enumerate(arrivals, 1):
                service = random.choices(list(SERVICES), weights=[v[0] for v in SERVICES.values()])[0]
                _, mins, desk, digital = SERVICES[service]
                start = max(t, heapq.heappop(free[desk]))
                duration = mins * random.uniform(0.6, 1.5)
                heapq.heappush(free[desk], start + timedelta(minutes=duration))
                visits.append([d, branch, f"T{token:03d}", t.strftime("%H:%M"), service, desk,
                               "Yes" if digital else "No",
                               round((start - t).total_seconds() / 60, 1), round(duration, 1),
                               d.strftime("%A"), "Yes" if salary else "No"])
    d += timedelta(days=1)

def save(name, head, rows):
    with open(name, "w", newline="") as f:
        w = csv.writer(f); w.writerow(head); w.writerows(rows)

save("visits.csv", ["date","branch","token","arrival_time","service","desk","could_be_digital",
                    "wait_minutes","service_minutes","day","salary_week"], visits)
save("staff_roster.csv", ["date","branch","desk","planned_staff","present_staff"], roster)

# sample feedback: long waits lead to more complaints (all comments are made up)
feedback = []
for v in random.sample(visits, 1500):
    wait = v[7]
    if wait > 10:
        theme, text = "Waiting time", random.choice(["Waited too long", "Queue was very slow", "Long wait at the counter"])
    else:
        theme, text = random.choice([("Staff behaviour", "Staff were helpful"), ("Staff behaviour", "Staff explained clearly"),
                                     ("Digital help", "Kiosk or app was confusing"), ("Process", "Too many forms to fill")])
    rating = random.randint(1, 3) if wait > 10 else random.randint(3, 5)
    feedback.append([v[0], v[1], v[4], theme, text, rating])
save("feedback.csv", ["date","branch","service","theme","comment","rating"], feedback)
