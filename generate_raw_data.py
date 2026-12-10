"""
Travelhigh - synthetic raw booking export generator (Stage 1)
-------------------------------------------------------------
Simulates a CRM/booking-system export for a boutique group-tour agency:
one row per booking, customer attributes repeated on every row.

Realistic data-quality problems are injected deliberately so the cleaning
step has something genuine to do. The latent persona used to simulate
behaviour is NOT written to the file (analysts would not have it).

Run:  python generate_raw_data.py   ->  travelhigh_raw_bookings.csv
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

SNAPSHOT = pd.Timestamp("2026-12-01")      # extract date
START = pd.Timestamp("2023-01-01")         # first booking in the system
N_CUST = 11_600

# ------------------------------------------------------------------ reference
COUNTRIES = {  # country: (weight, [cities])
    "United States":  (0.36, ["New York", "Los Angeles", "Chicago", "Boston", "Seattle", "Austin", "Denver", "Miami"]),
    "United Kingdom": (0.15, ["London", "Manchester", "Bristol", "Edinburgh", "Leeds"]),
    "Canada":         (0.08, ["Toronto", "Vancouver", "Montreal", "Calgary"]),
    "Australia":      (0.08, ["Sydney", "Melbourne", "Brisbane", "Perth"]),
    "Germany":        (0.07, ["Berlin", "Munich", "Hamburg", "Frankfurt"]),
    "India":          (0.07, ["Mumbai", "Bengaluru", "Delhi", "Vadodara", "Pune", "Ahmedabad"]),
    "France":         (0.05, ["Paris", "Lyon", "Marseille"]),
    "Singapore":      (0.05, ["Singapore"]),
    "United Arab Emirates": (0.05, ["Dubai", "Abu Dhabi"]),
    "Netherlands":    (0.04, ["Amsterdam", "Rotterdam", "Utrecht"]),
}
c_names = list(COUNTRIES)
c_w = np.array([COUNTRIES[c][0] for c in c_names]); c_w /= c_w.sum()

# destination: (tour_type, price per person USD, typical days)
TOURS = {
    "Japan Cherry Blossom":      ("Cultural",  5200, 12),
    "Italy Wine & Food":         ("Culinary",  4600, 9),
    "Kenya Safari":              ("Wildlife",  6800, 10),
    "Iceland Northern Lights":   ("Adventure", 4300, 7),
    "Peru & Machu Picchu":       ("Trekking",  3900, 11),
    "Vietnam Heritage":          ("Cultural",  2900, 12),
    "Morocco Kasbahs":           ("Cultural",  2600, 8),
    "Greek Islands Sailing":     ("Adventure", 3800, 8),
    "Patagonia Trek":            ("Trekking",  5400, 13),
    "Rajasthan Palaces":         ("Luxury",    4100, 10),
    "Antarctica Expedition":     ("Luxury",   12500, 14),
    "Norway Fjords":             ("Adventure", 4700, 9),
    "Tuscany Culinary Retreat":  ("Culinary",  5100, 7),
    "Tanzania Serengeti":        ("Wildlife",  7400, 9),
    "Maldives Wellness":         ("Luxury",    8200, 8),
}
dest = list(TOURS)

# persona: share, age range, lambda extra bookings, pp price multiplier,
#          party probs (solo, couple, family, friends), discount mean, preferred types
PERSONAS = {
    "retired_explorer":  dict(p=0.22, age=(60, 79), lam=1.3, mult=1.00, party=[.10,.70,.05,.15], disc=.04,
                              types={"Cultural":.35,"Wildlife":.25,"Culinary":.2,"Luxury":.1,"Adventure":.05,"Trekking":.05}),
    "young_adventurer":  dict(p=0.25, age=(21, 35), lam=0.35, mult=0.75, party=[.25,.15,.00,.60], disc=.08,
                              types={"Adventure":.35,"Trekking":.30,"Cultural":.15,"Culinary":.1,"Wildlife":.05,"Luxury":.05}),
    "family_traveller":  dict(p=0.25, age=(34, 53), lam=0.55, mult=0.95, party=[.00,.05,.85,.10], disc=.06,
                              types={"Cultural":.25,"Wildlife":.25,"Adventure":.2,"Culinary":.15,"Luxury":.1,"Trekking":.05}),
    "luxury_pro":        dict(p=0.13, age=(38, 62), lam=1.1, mult=1.45, party=[.20,.50,.10,.20], disc=.01,
                              types={"Luxury":.5,"Culinary":.2,"Wildlife":.15,"Cultural":.1,"Adventure":.05,"Trekking":.0}),
    "deal_seeker":       dict(p=0.15, age=(25, 66), lam=0.25, mult=0.70, party=[.20,.30,.20,.30], disc=.20,
                              types={"Cultural":.3,"Adventure":.25,"Culinary":.15,"Trekking":.15,"Wildlife":.1,"Luxury":.05}),
}
pnames = list(PERSONAS)
pprob = np.array([PERSONAS[p]["p"] for p in pnames])

FIRST_F = ["Olivia","Emma","Ava","Sophia","Isabella","Mia","Charlotte","Amelia","Priya","Ananya","Hannah","Chloe","Lena","Sara","Fatima","Grace","Nora","Maya","Julia","Elena"]
FIRST_M = ["Liam","Noah","Oliver","James","Lucas","Henry","Arjun","Rohan","Ethan","Daniel","Mateo","Jonas","Omar","Felix","Samuel","Leo","Aiden","Hugo","Vikram","Max"]
LAST = ["Smith","Johnson","Patel","Brown","Williams","Jones","Garcia","Miller","Davis","Wilson","Taylor","Anderson","Thomas","Moore","Martin","Jackson","Lee","Thompson","White","Harris","Clark","Lewis","Walker","Hall","Young","Allen","King","Wright","Scott","Green","Baker","Adams","Nelson","Hill","Mehta","Shah","Muller","Schmidt","Dubois","Tan","Khan","Singh","Van Dijk","Rossi","Nguyen"]
ACQ = ["Website", "Referral", "Travel Fair", "Email Campaign", "Social Media", "Phone"]

# ------------------------------------------------------------------ customers
cust = pd.DataFrame({"cust_num": np.arange(1, N_CUST + 1)})
cust["persona"] = rng.choice(pnames, N_CUST, p=pprob)
ages = np.zeros(N_CUST, dtype=int)
for p in pnames:
    m = cust.persona == p
    lo, hi = PERSONAS[p]["age"]
    ages[m] = np.clip(rng.normal((lo + hi) / 2, (hi - lo) / 4.5, m.sum()), lo, hi).round().astype(int)
cust["age"] = ages
gender = rng.choice(["Female", "Male", "Non-binary"], N_CUST, p=[0.54, 0.43, 0.03])
cust["gender"] = gender
cust["country"] = rng.choice(c_names, N_CUST, p=c_w)
cust["city"] = [rng.choice(COUNTRIES[c][1]) for c in cust.country]
cust["first_name"] = [rng.choice(FIRST_F if g == "Female" else FIRST_M if g == "Male" else FIRST_F + FIRST_M) for g in gender]
cust["last_name"] = rng.choice(LAST, N_CUST)
cust["email"] = [f"{f.lower()}.{l.lower().replace(' ', '')}{n}@{rng.choice(['gmail.com','yahoo.com','outlook.com','icloud.com','proton.me'])}"
                 for f, l, n in zip(cust.first_name, cust.last_name, cust.cust_num)]
cust["newsletter_optin"] = rng.choice(["Yes", "No"], N_CUST, p=[0.62, 0.38])
cust["acq_channel"] = rng.choice(ACQ, N_CUST, p=[.30, .22, .10, .16, .14, .08])
cust["n_bookings"] = 1 + np.array([rng.poisson(PERSONAS[p]["lam"]) for p in cust.persona])
cust["n_bookings"] = cust.n_bookings.clip(upper=11)
span = (SNAPSHOT - START).days
# customers join through the window, slightly more in recent years (growth)
join_offset = (rng.beta(1.25, 1.0, N_CUST) * (span - 30)).astype(int)
cust["signup_date"] = START + pd.to_timedelta(join_offset, unit="D")

# ------------------------------------------------------------------ bookings
rows = []
for r in cust.itertuples():
    P = PERSONAS[r.persona]
    t_prev = r.signup_date
    for k in range(r.n_bookings):
        gap = int(rng.integers(0, 40)) if k == 0 else int(rng.integers(120, 480))
        bdate = t_prev + pd.Timedelta(days=gap)
        if bdate > SNAPSHOT - pd.Timedelta(days=1):
            break
        t_prev = bdate
        # tour choice by persona preference
        tt = rng.choice(list(P["types"]), p=np.array(list(P["types"].values())) / sum(P["types"].values()))
        pool = [d for d in dest if TOURS[d][0] == tt]
        d = rng.choice(pool)
        party = rng.choice(["Solo", "Couple", "Family", "Friends"], p=P["party"])
        trav = {"Solo": 1, "Couple": 2,
                "Family": int(rng.choice([3, 4, 5, 6], p=[.3, .45, .15, .1])),
                "Friends": int(rng.choice([2, 3, 4, 5, 6, 8], p=[.2, .25, .25, .12, .12, .06]))}[party]
        disc = float(np.clip(rng.normal(P["disc"], 0.04), 0, 0.35))
        pp = TOURS[d][1] * P["mult"] * rng.lognormal(0, 0.12)
        value = round(pp * trav * (1 - disc), 2)
        lead = int(np.clip(rng.gamma(4, 28), 14, 420))
        tdate = bdate + pd.Timedelta(days=lead)
        cancelled = rng.random() < (0.05 + 0.05 * (P["disc"] > .15) + 0.02 * (lead > 250))
        status = "Cancelled" if cancelled else ("Completed" if tdate <= SNAPSHOT else "Upcoming")
        rating = np.nan
        if status == "Completed" and rng.random() < 0.62:
            rating = int(np.clip(np.round(rng.normal(4.35 - 0.3 * (P["disc"] > .15), 0.7)), 1, 5))
        rows.append(dict(
            customer_id=f"C{r.cust_num:05d}", first_name=r.first_name, last_name=r.last_name, email=r.email,
            age=r.age, gender=r.gender, country=r.country, city=r.city, signup_date=r.signup_date,
            newsletter_optin=r.newsletter_optin,
            booking_date=bdate, travel_date=tdate, destination=d, tour_type=tt, travel_party=party,
            num_travellers=trav, booking_value=value, discount_pct=round(disc * 100, 1),
            booking_channel=r.acq_channel if k == 0 else rng.choice(ACQ, p=[.45, .1, .05, .25, .05, .10]),
            payment_method=rng.choice(["Credit Card", "Bank Transfer", "Instalment Plan", "PayPal"], p=[.45, .2, .25, .1]),
            booking_status=status, satisfaction_rating=rating,
        ))
df = pd.DataFrame(rows)
df.insert(0, "booking_id", [f"B{i:06d}" for i in rng.permutation(np.arange(1, len(df) + 1))])
df = df.sort_values(["booking_date", "booking_id"]).reset_index(drop=True)
n = len(df)
print("clean-universe bookings:", n, " customers:", df.customer_id.nunique())

# =============================================================== inject dirt
def pick(frac):
    return rng.random(n) < frac

# --- duplicate customer records: same person, new customer_id on some bookings
dup_cust = rng.choice(df.customer_id.unique(), int(0.025 * df.customer_id.nunique()), replace=False)
for c in dup_cust:
    idx = df.index[df.customer_id == c]
    if len(idx) >= 2:
        chosen = rng.choice(idx, size=max(1, len(idx) // 2), replace=False)
        df.loc[chosen, "customer_id"] = "C9" + c[2:]  # shadow id e.g. C900123

# --- text columns: whitespace / casing noise
for col in ["first_name", "last_name", "city"]:
    s = df[col].astype(object)
    m = pick(0.07); s[m] = s[m].str.upper()
    m = pick(0.05); s[m] = s[m].str.lower()
    m = pick(0.06); s[m] = "  " + s[m] + " "
    df[col] = s
s = df["email"].astype(object)
m = pick(0.05); s[m] = s[m].str.upper()
m = pick(0.04); s[m] = " " + s[m] + " "
m = pick(0.045); s[m] = np.where(rng.random(m.sum()) < .5, None, "")
df["email"] = s

# --- gender label variants
gmap = {"Female": ["Female", "F", "female", "f", "FEMALE", "Woman"],
        "Male": ["Male", "M", "male", "m", "MALE", "Man"],
        "Non-binary": ["Non-binary", "NB", "Nonbinary", "Other", "Prefer not to say"]}
df["gender"] = [rng.choice(gmap[g], p=[.5, .2, .1, .08, .07, .05][:len(gmap[g])] / np.sum([.5, .2, .1, .08, .07, .05][:len(gmap[g])]))
                if rng.random() < .55 else g for g in df.gender]
df.loc[pick(0.03), "gender"] = np.nan
df.loc[pick(0.015), "gender"] = ""

# --- country variants
cmap = {"United States": ["USA", "U.S.", "US", "united states", "United States of America"],
        "United Kingdom": ["UK", "U.K.", "Great Britain", "england", "GB"],
        "United Arab Emirates": ["UAE", "U.A.E"], "Netherlands": ["Holland", "The Netherlands", "NL"],
        "Germany": ["Deutschland", "DE"], "India": ["IN", "india"], "Canada": ["CAN", "canada"],
        "Australia": ["AUS", "australia"], "France": ["FR", "france"], "Singapore": ["SG", "singapore"]}
mm = pick(0.12)
df["country"] = [rng.choice(cmap[c]) if (m and c in cmap) else c for c, m in zip(df.country, mm)]
df.loc[pick(0.01), "country"] = np.nan

# --- city typos
typo = {"Los Angeles": "Los Angles", "Manchester": "Manchestor", "Bengaluru": "Bangalore", "Melbourne": "Melborne",
        "Vancouver": "Vancover", "Edinburgh": "Edinburg", "Amsterdam": "Amsterdm", "Munich": "Munchen"}
df["city"] = [typo.get(c.strip(), c) if rng.random() < .35 and c.strip() in typo else c for c in df.city]

# --- age problems
age = df["age"].astype(float)
age[pick(0.06)] = np.nan
m = pick(0.004); age[m] = rng.choice([-1, 0, 5, 150, 999, 200], m.sum())
df["age"] = age

# --- dates in mixed formats / invalid
def fmt_dates(series, bad=0.004):
    out = []
    for v in series:
        u = rng.random()
        if pd.isna(v):
            out.append(None)
        elif u < 0.62:
            out.append(v.strftime("%Y-%m-%d"))
        elif u < 0.82:
            out.append(v.strftime("%d %b %Y"))
        elif u < 0.97:
            out.append(v.strftime("%b %d, %Y"))
        else:
            out.append(v.strftime("%d/%m/%Y") if v.day > 12 else v.strftime("%Y/%m/%d"))
    out = np.array(out, dtype=object)
    m = rng.random(len(out)) < bad
    out[m] = rng.choice(["N/A", "0000-00-00", "TBD", ""], m.sum())
    return out

# future-dated typos in booking_date (year typo) before formatting
fut = pick(0.003)
df.loc[fut, "booking_date"] = df.loc[fut, "booking_date"] + pd.DateOffset(years=2)
# signup after first booking (migration artefact)
late = pick(0.02)
df.loc[late, "signup_date"] = df.loc[late, "booking_date"] + pd.to_timedelta(rng.integers(5, 400, late.sum()), unit="D")
for c in ["signup_date", "booking_date", "travel_date"]:
    df[c] = fmt_dates(df[c])
# travel date missing sometimes
df.loc[pick(0.02), "travel_date"] = np.nan

# --- booking_value: formats, nulls, negatives, zeros, extreme values
bv = df["booking_value"].astype(object)
m = pick(0.22); bv[m] = ["$" + f"{float(x):,.2f}" for x in bv[m]]
m = pick(0.05); bv[m] = [f"{float(x):.0f} USD" if not isinstance(x, str) else x for x in bv[m]]
idx = df.index[pick(0.004)]; bv[idx] = [-abs(float(str(x).replace("$", "").replace(",", "").replace(" USD", ""))) for x in bv[idx]]
idx = df.index[pick(0.003)]; bv[idx] = 0
idx = df.index[pick(0.0025)]; bv[idx] = [float(str(x).replace("$", "").replace(",", "").replace(" USD", "")) * 100 for x in bv[idx]]
bv[pick(0.01)] = np.nan
df["booking_value"] = bv

# --- travellers & discount
nt = df["num_travellers"].astype(float)
nt[pick(0.01)] = np.nan
m = pick(0.003); nt[m] = rng.choice([0, -2, 45, 99], m.sum())
df["num_travellers"] = nt
dp = df["discount_pct"].astype(object)
m = pick(0.15); dp[m] = [f"{x}%" for x in dp[m]]
dp[pick(0.04)] = np.nan
m = pick(0.002); dp[m] = rng.choice([150, 999, -5], m.sum())
df["discount_pct"] = dp

# --- categorical variants
chmap = {"Website": ["website", "Web", "WEBSITE", "web site"], "Social Media": ["Social", "FB/IG", "social media", "Instagram"],
         "Email Campaign": ["Email", "email campaign", "Newsletter"], "Referral": ["referral", "Friend referral"],
         "Travel Fair": ["Travel fair", "Expo"], "Phone": ["phone", "Call"]}
df["booking_channel"] = [rng.choice(chmap[c]) if (rng.random() < .15 and c in chmap) else c for c in df.booking_channel]
df.loc[pick(0.05), "booking_channel"] = np.nan
stmap = {"Completed": ["completed", "COMPLETE", "Complete"], "Cancelled": ["canceled", "CANCELLED", "Cxl", "cancelled"],
         "Upcoming": ["Confirmed", "upcoming", "Booked"]}
df["booking_status"] = [rng.choice(stmap[c]) if rng.random() < .12 else c for c in df.booking_status]
df.loc[pick(0.004), "booking_status"] = np.nan
pm = {"Credit Card": ["credit card", "CC", "Card"], "Bank Transfer": ["bank transfer", "Wire", "BT"],
      "Instalment Plan": ["Installment Plan", "instalments", "EMI"], "PayPal": ["Paypal", "paypal"]}
df["payment_method"] = [rng.choice(pm[c]) if rng.random() < .1 else c for c in df.payment_method]
df.loc[pick(0.02), "payment_method"] = np.nan
df["travel_party"] = [str(x).lower() if rng.random() < .05 else x for x in df.travel_party]
df.loc[pick(0.015), "travel_party"] = np.nan
df.loc[pick(0.006), "newsletter_optin"] = np.nan
df["newsletter_optin"] = [rng.choice(["Y", "N", "TRUE", "FALSE", "1", "0"]) if (rng.random() < .1 and isinstance(x, str)) else x for x in df.newsletter_optin]

# --- satisfaction rating oddities
sr = df["satisfaction_rating"].astype(float)
m = pick(0.003); sr[m] = rng.choice([0, 6, 9, 10], m.sum())
df["satisfaction_rating"] = sr

# --- exact duplicate rows
dups = df.sample(frac=0.02, random_state=7)
df = pd.concat([df, dups], ignore_index=True).sample(frac=1, random_state=11).reset_index(drop=True)

# --- a few blank-ish junk rows / test accounts
test = df.sample(12, random_state=3).copy()
test["email"] = "test@travelhigh.com"; test["first_name"] = "TEST"; test["last_name"] = "ACCOUNT"
test["booking_id"] = [f"B9{i:05d}" for i in range(len(test))]; test["customer_id"] = "C99999"
df = pd.concat([df, test], ignore_index=True).sample(frac=1, random_state=5).reset_index(drop=True)

df.to_csv("travelhigh_raw_bookings.csv", index=False)
print("raw rows written:", len(df), "| columns:", len(df.columns))
