"""Reproduce every value reported in the letter.
Writes RESULTS-01-manuscript-value-check.csv and exits 1 on any mismatch."""
import sys
import numpy as np
import pandas as pd
from scipy import optimize, stats

# Published inputs
PREV_BLACK, PREV_WHITE = 102.17, 33.54   # diagnosed prevalence per 100,000, ref 1
REGISTRY_BLACK, REGISTRY_WHITE = 232, 707  # CARS Table 3 (ref 9): African American/Black and Caucasian
REGISTRY_RACE_REPORTED, REGISTRY_ASIAN, REGISTRY_OTHER = 967, 18, 10  # same table, ATTR column
CLAIMS_BLACK_PCT, CLAIMS_WHITE_PCT = 28.8, 54.1  # diagnosed claims cohort, ref 1
RADIUS_MI = 50

trials = pd.read_csv("DATA-01-pooled-trials.csv")
landmark = pd.read_csv("DATA-02-landmark-trials.csv")
sites = pd.read_csv("DATA-03-us-sites.csv")
county = pd.read_csv("DATA-04-county-population.csv", dtype={"fips": str})
nhanes = pd.read_csv("DATA-05-nhanes-creatinine.csv")
audit = pd.read_csv("DATA-06-reporting-audit.csv")
CHECKS = []


def show(label, value, reported, source="letter"):
    ok = str(value).replace(",", "") == str(reported).replace(",", "")
    CHECKS.append(dict(quantity=label, reported=reported, recomputed=value, source=source, status="PASS" if ok else "FAIL"))
    print(f"{'' if ok else 'FAIL '}{label:<62} {value:>22}   ({source}: {reported})")


def check(label, ok, detail=""):
    CHECKS.append(dict(quantity=label, reported="", recomputed=detail, source="input validation", status="PASS" if ok else "FAIL"))
    if not ok:
        print(f"FAIL {label}: {detail}")


# 0. Input validation
EXPECTED = {"ATTR-ACT": ("NCT01994889", 0, 25), "APOLLO-B": ("NCT03997383", 1, 30), "ATTRibute-CM": ("NCT03860935", 0, 15),
            "CARDIO-TTRansform": ("NCT04136171", 6, 30), "HELIOS-B": ("NCT04153149", 1, 30)}  # NCT, randomized not in race population, eGFR floor
check("Pooled trials are the 5 expected trials", dict(zip(trials.trial, trials.nct_id)) == {k: v[0] for k, v in EXPECTED.items()})
check("Race rows sum to each race population", (trials.black + trials.white + trials.other_or_not_reported == trials.race_population).all())
check("Randomized minus race population is 0, 1, 0, 6, 1", all(r.randomized - r.race_population == EXPECTED[r.trial][1] for r in trials.itertuples()))
check("eGFR floors are 25, 30, 15, 30, 30", all(r.egfr_exclusion_below == EXPECTED[r.trial][2] for r in trials.itertuples()))
check("Denominators positive and at least numerators",
      (trials.variant_denominator >= trials.variant_attr).all() and (trials.us_denominator.dropna() >= trials.us_enrolled.dropna()).all())
check("DATA-02 has 23 unique trials", landmark.nct_id.is_unique and len(landmark) == 23)
check("DATA-02 pooled trials match DATA-01", set(landmark.nct_id[landmark.analysis == "pooled"]) == set(trials.nct_id))
check("DATA-06 covers exactly the 5 pooled trials", set(audit.trial) == set(EXPECTED))
for t in EXPECTED:
    a = audit[audit.trial == t]
    has_table = (a.value[a.item == "representativeness table"] == "yes").any()
    check(f"DATA-06 {t}: table flag agrees with DATA-01", has_table == (trials.set_index("trial").ancestry_or_v142i_in_race_row[t] != "no table"))

# 1. Trial selection
show("Screened registry records", len(pd.read_csv("DATA-00-screened-trials.csv")), "918")
show("Landmark ATTR-CM trials", len(landmark), "23")
show("Landmark trials reporting race", (landmark.reports_race == "yes").sum(), "9")
show("Trials without race data that are ongoing", ((landmark.reports_race == "no") & (landmark.ongoing == "yes")).sum(), "12")
show("Pooled trials", (landmark.analysis == "pooled").sum(), "5")

# 2. Pooled Black proportion: count, then random-effects meta-analysis (logit, REML, Hartung-Knapp)
b, w = trials.black.to_numpy(float), trials.white.to_numpy(float)
k = len(trials)
trials["pct"] = 100 * b / (b + w)
expit = lambda x: 100 / (1 + np.exp(-x))
y, v = np.log(b / w), 1 / b + 1 / w


def reml_nll(t2):
    wt = 1 / (v + t2)
    mu = (wt * y).sum() / wt.sum()
    return 0.5 * (np.log(v + t2).sum() + np.log(wt.sum()) + (wt * (y - mu) ** 2).sum())


tau2 = optimize.minimize_scalar(reml_nll, bounds=(0, 5), method="bounded", options={"xatol": 1e-10}).x
wt = 1 / (v + tau2)
mu = (wt * y).sum() / wt.sum()
se_hk = np.sqrt((wt * (y - mu) ** 2).sum() / (k - 1) / wt.sum())
half = stats.t.ppf(0.975, k - 1) * se_hk
est, lo, hi = expit(mu), expit(mu - half), expit(mu + half)
wf = 1 / v
q = (wf * (y - (wf * y).sum() / wf.sum()) ** 2).sum()
show("Black of Black or White participants", f"{b.sum():.0f} of {b.sum() + w.sum():.0f}", "282 of 3,295")
show("Pooled count, %", f"{100 * b.sum() / (b.sum() + w.sum()):.2f}", "8.56")
show("Random-effects Black proportion, % (95% CI)", f"{est:.2f} ({lo:.2f}-{hi:.2f})", "8.76 (5.34-14.07)")
show("I2, %", f"{100 * (q - (k - 1)) / q:.0f}", "87")
show("Trial-level range", " to ".join(f"{int(x.black)}/{int(x.black + x.white)} ({x.pct:.1f}%)" for x in trials.sort_values("pct").iloc[[0, -1]].itertuples()),
     "30/585 (5.1%) to 63/420 (15.0%)")

# 3. Benchmarks and participation ratios
share = lambda bl, wh: 100 * bl / (bl + wh)
band_sum = lambda df, race, bands: df[[f"{race}_{x}" for x in bands]].to_numpy().sum()
age = {"55": ["55_64", "65_74", "75_84", "85p"], "65": ["65_74", "75_84", "85p"], "75": ["75_84", "85p"]}
nat = {a: share(band_sum(county, "black", c), band_sum(county, "white", c)) for a, c in age.items()}


def miles(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    h = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 3958.8 * np.arcsin(np.sqrt(h))


catch, pool_b, pool_w = {}, 0, 0
for nct, s in sites.groupby("nct_id"):  # a county is in a trial's catchment if its Census internal point is within 50 miles of any site city
    d = miles(s.lat.to_numpy()[:, None], s.lon.to_numpy()[:, None], county.lat.to_numpy()[None], county.lon.to_numpy()[None])
    inside = county[(d <= RADIUS_MI).any(0)]
    cb, cw = band_sum(inside, "black", age["65"]), band_sum(inside, "white", age["65"])
    catch[nct] = share(cb, cw)
    pool_b, pool_w = pool_b + cb, pool_w + cw  # trial catchments summed; a county counts once per trial
catchment = share(pool_b, pool_w)
r = PREV_BLACK / PREV_WHITE
weight = lambda p: 100 * r * (p / 100) / ((1 - p / 100) + r * (p / 100))
assert REGISTRY_BLACK + REGISTRY_WHITE + REGISTRY_ASIAN + REGISTRY_OTHER == REGISTRY_RACE_REPORTED
general = {"US adults >=55 y": nat["55"], "US adults >=65 y": nat["65"], "US adults >=75 y": nat["75"]}
disease = {"Specialty ATTR registry": share(REGISTRY_BLACK, REGISTRY_WHITE), "Disease-weighted US adults >=65 y": weight(nat["65"]),
           "Diagnosed claims cohort": share(CLAIMS_BLACK_PCT, CLAIMS_WHITE_PCT), "Disease-weighted population within 50 miles": weight(catchment)}
benchmarks = {**general, "Population >=65 y within 50 miles of US sites": catchment, **disease}
ratio = {n: (est / p, lo / p, hi / p) for n, p in benchmarks.items()}
print("\nFigure 1A (benchmark Black % | participation ratio, 95% CI)")
for n, p in benchmarks.items():
    print("  {:<46} {:6.1f} | {:.2f} ({:.2f}-{:.2f})".format(n, p, *ratio[n]))
rng = lambda names: "{:.2f}-{:.2f}".format(min(ratio[n][0] for n in names), max(ratio[n][0] for n in names))
show("Ratio range, general population", rng(general), "0.72-0.93")
show("Ratio range, disease-related", rng(disease), "0.25-0.35")
show("General-population CIs that include parity", sum(ratio[n][1] <= 1 <= ratio[n][2] for n in general), "3")
show("Disease-related CIs that exclude parity", sum(ratio[n][2] < 1 for n in disease), "4")
for n, rep_ in zip(general, ["0.72 (0.44-1.16)", "0.82 (0.50-1.31)", "0.93 (0.57-1.50)"]):
    show(f"Ratio, {n}", "{:.2f} ({:.2f}-{:.2f})".format(*ratio[n]), rep_, "response")
show("Ratio, catchment", "{:.2f} ({:.2f}-{:.2f})".format(*ratio["Population >=65 y within 50 miles of US sites"]), "0.57 (0.35-0.92)", "response")
show("Disease-related upper CI limits", "{:.2f}-{:.2f}".format(min(ratio[n][2] for n in disease), max(ratio[n][2] for n in disease)), "0.40-0.57", "response")
show("Ratio vs adults >=75 y and vs disease-weighted catchment", f"{ratio['US adults >=75 y'][0]:.2f}, {ratio['Disease-weighted population within 50 miles'][0]:.2f}", "0.93, 0.25")
show("Registry Black of Black or White patients", f"{REGISTRY_BLACK} of {REGISTRY_BLACK + REGISTRY_WHITE}", "232 of 939")
show("Claims cohort Black proportion, %", f"{disease['Diagnosed claims cohort']:.1f}", "34.7", "figure")

# 4. Trial catchments and possible Black proportion at US sites (Figure 1B)
trials["catchment"] = trials.nct_id.map(catch)
show("Catchment Black proportion range, %", f"{trials.catchment.min():.1f}-{trials.catchment.max():.1f}", "14.4-16.5")
show("National Black proportion, adults >=65 y, %", f"{nat['65']:.1f}", "10.7")
us = trials.dropna(subset=["us_enrolled"]).set_index("trial").loc[["ATTR-ACT", "ATTRibute-CM", "APOLLO-B"]]
us_max = 100 * us.black / us.us_enrolled  # every Black participant enrolled in the US; denominator is US participants of any race
show("Maximum Black proportion at US sites, %", ", ".join(f"{x:.1f}" for x in us_max), "22.6, 25.2, 32.0")
show("Black participants / US participants", ", ".join(f"{int(x.black)}/{int(x.us_enrolled)}" for x in us.itertuples()), "63/279, 30/119, 31/97", "figure")
show("Catchment proportions of the same trials, %", ", ".join(f"{x:.1f}" for x in us.catchment), "15.5, 14.9, 15.8", "response")
show("Trials whose maximum exceeds the catchment proportion", int((us_max > us.catchment).sum()), "3")
show("US enrollment, % (ATTR-ACT, APOLLO-B, ATTRibute-CM)", ", ".join(f"{100 * us.us_enrolled[t] / us.us_denominator[t]:.0f}" for t in ["ATTR-ACT", "APOLLO-B", "ATTRibute-CM"]), "63, 27, 19")
show("Trials not reporting US enrollment", ", ".join(trials.trial[trials.us_enrolled.isna()]), "CARDIO-TTRansform, HELIOS-B", "response")

# 5. Renal exclusion at each trial's own eGFR threshold
scr, yrs, fem, blk = nhanes.creatinine_mg_dl, nhanes.age, nhanes.female == 1, nhanes.race == "Black"
kap = np.where(fem, 0.7, 0.9)
EGFR = {"2021": 142 * np.minimum(scr / kap, 1) ** np.where(fem, -0.241, -0.302) * np.maximum(scr / kap, 1) ** -1.200 * 0.9938 ** yrs * np.where(fem, 1.012, 1.0),
        "CKD-EPI 2009": 141 * np.minimum(scr / kap, 1) ** np.where(fem, -0.329, -0.411) * np.maximum(scr / kap, 1) ** -1.209 * 0.993 ** yrs * np.where(fem, 1.018, 1.0) * np.where(blk, 1.159, 1.0),
        "MDRD": 175 * scr ** -1.154 * yrs ** -0.203 * np.where(fem, 0.742, 1.0) * np.where(blk, 1.212, 1.0)}
show("NHANES adults >=65 y, Black / White (n)", f"{blk.sum()} / {(~blk).sum()}", "447 / 1,012")


def design_ci(below, domain):
    """Survey-weighted percentage with a Taylor-linearized logit 95% CI."""
    wgt = nhanes.weight_mec * domain
    p = (wgt * below).sum() / wgt.sum()
    z = pd.DataFrame({"h": nhanes.strata, "i": nhanes.psu, "z": wgt * (below - p) / wgt.sum()}).groupby(["h", "i"]).z.sum().reset_index()
    var = sum(len(g) / (len(g) - 1) * ((g.z - g.z.mean()) ** 2).sum() for _, g in z.groupby("h") if len(g) > 1)
    hw = stats.t.ppf(0.975, len(z) - z.h.nunique()) * np.sqrt(var) / (p * (1 - p))
    lg = np.log(p / (1 - p))
    return 100 * p, expit(lg - hw), expit(lg + hw)


excl = {(eq, c, g): design_ci((EGFR[eq] < c).astype(float), (nhanes.race == g).astype(float))
        for eq in EGFR for c in (15, 25, 30) for g in ("Black", "White")}
for g, rep_ in (("Black", "1.4, 3.1, 6.3"), ("White", "0.2, 0.6, 1.0")):
    show(f"Excluded at eGFR <15, <25, <30, {g}, %", ", ".join(f"{excl['2021', c, g][0]:.1f}" for c in (15, 25, 30)), rep_)
show("eGFR <30, 95% CI, Black", "{1:.1f}-{2:.1f}".format(*excl["2021", 30, "Black"]), "3.8-10.1")
show("eGFR <30, 95% CI, White", "{1:.1f}-{2:.1f}".format(*excl["2021", 30, "White"]), "0.5-1.8")
below_n = {g: [int(((EGFR["2021"] < c) & (nhanes.race == g)).sum()) for c in (15, 25, 30)] for g in ("Black", "White")}
show("NHANES participants below each threshold, Black / White (n)", f"{min(below_n['Black'])} to {max(below_n['Black'])} / {min(below_n['White'])} to {max(below_n['White'])}", "7 to 29 / 3 to 13")


def gap_reduction(floor_of, equation_of, enrolled):
    """Disease-benchmark gap closed, %, with exclusions weighted by each trial's Black or White enrollment."""
    wts = (trials.black + trials.white) / (trials.black + trials.white).sum()
    keep = {g: sum(wt_ * (1 - excl[equation_of(x), floor_of(x), g][0] / 100) for wt_, x in zip(wts, trials.itertuples())) for g in ("Black", "White")}
    out = []
    for p in disease.values():
        after = 100 * (p / 100) * keep["Black"] / ((p / 100) * keep["Black"] + (1 - p / 100) * keep["White"])
        out.append(100 * (p - after) / (p - enrolled))
    return f"{min(out):.1f}-{max(out):.1f}"


own = lambda x: x.egfr_exclusion_below
stated = lambda x: x.egfr_equation_stated if x.egfr_equation_stated in EGFR else "2021"
show("Gap reduction, trial-specific thresholds, %", gap_reduction(own, lambda x: "2021", est), "3.7-5.0")
show("Gap reduction, trial-specific thresholds and stated equations, %", gap_reduction(own, stated, est), "2.8-3.9", "response")
show("Aged >=85 y among adults >=65 y, Black / White, %",
     f"{100 * county.black_85p.sum() / band_sum(county, 'black', age['65']):.1f} / {100 * county.white_85p.sum() / band_sum(county, 'white', age['65']):.1f}", "9.5 / 11.9")

# 6. Trial reporting
tables = trials[trials.ancestry_or_v142i_in_race_row != "no table"]
show("Trials citing African ancestry or p.V142I / with table", f"{(tables.ancestry_or_v142i_in_race_row == 'yes').sum()} / {len(tables)}", "3 / 4")
bm = audit[audit.item == "Black proportion compared with a disease-burden benchmark"]
show("Tables comparing Black enrollment with a disease-burden benchmark", f"{(bm.value == 'yes').sum()} of {len(bm)}", "0 of 4")
rep = trials[trials.claims_representative == 1]
show("Black % of all participants, trials claiming representativeness",
     ", ".join(f"{round(100 * x.black / x.race_population, d):g}" for x, d in zip(rep.itertuples(), (1, 0))), "4.7, 8")
vs = (100 * trials.variant_attr / trials.variant_denominator)
show("Variant ATTR-CM share range, %", f"{vs.min():.1f}-{vs.max():.1f}", "9.7-24.0")
show("Variant share by trial, %", ", ".join(f"{t} {x:.1f}" for t, x in sorted(zip(trials.trial, vs), key=lambda z: z[1])),
     "ATTRibute-CM 9.7, HELIOS-B 11.6, CARDIO-TTRansform 14.7, APOLLO-B 19.8, ATTR-ACT 24.0", "response")

# 7. Summary
out = pd.DataFrame(CHECKS)
out.to_csv("RESULTS-01-manuscript-value-check.csv", index=False)
n_fail = int((out.status == "FAIL").sum())
print(f"\n{len(out) - n_fail} of {len(out)} checks passed; written to RESULTS-01-manuscript-value-check.csv")
sys.exit(1 if n_fail else 0)
