Black representation in transthyretin amyloid cardiomyopathy trials

RUN
  pip install numpy pandas scipy
  python CODE-01-reproduce-results.py      reproduces all reported values
  python CODE-00-build-inputs.py           optional; rebuilds DATA-02 to DATA-05 from
                                           public sources (needs CENSUS_API_KEY)
  Tested with Python 3.13.18, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1.

FILES
  DATA-00  918 screened registry records with coded fields
  DATA-01  Race, US enrollment, variant counts and eGFR exclusion for the 5 pooled trials
  DATA-02  23 landmark trials
  DATA-03  US site coordinates of the pooled trials
  DATA-04  Black and White adults by county and age band
  DATA-05  NHANES participants aged 65 years or older with creatinine
  DATA-06  Representativeness reporting audit

COLUMNS
  Missing values are empty cells. Registry codes are ClinicalTrials.gov API v2 values.

DATA-00  nct_id; snapshot_date; acronym; phase; allocation (empty for single-group
         studies); status; enrollment; enrollment_type; start_date; completion_date;
         results_posted; ttr_keyword, alzheimer_keyword (text flags); ttr_population,
         phenotype (CM, PN, mixed, other, healthy), intent, disease_modifying (coded);
         landmark_tier (A, B1, B2); intervention_model, arm_groups (retrieved
         2026-11-06); brief_title, conditions, interventions
DATA-01  trial; nct_id; black, white, other_or_not_reported; race_population;
         randomized; race_source; us_enrolled, us_denominator; variant_attr,
         variant_denominator; egfr_exclusion_below (mL/min/1.73 m2);
         egfr_equation_stated (as named in the eligibility criterion);
         ancestry_or_v142i_in_race_row (yes, no, no table); claims_representative
         (1 = yes); race_locator, us_locator, variant_locator, egfr_locator (source)
DATA-02  nct_id; acronym; tier; phase; design; status; completion_date;
         results_posted; ongoing; reports_race; analysis (pooled or exclusion reason)
DATA-03  nct_id; city; state; lat, lon (registry geoPoint for the city)
DATA-04  fips; name; lat, lon (county internal point); black_ and white_ counts for
         ages 55_64, 65_74, 75_84, 85p
DATA-05  SEQN; race (non-Hispanic Black or White); age (top-coded at 80); female
         (1 = yes); creatinine_mg_dl; weight_mec (WTMECPRP); strata (SDMVSTRA); psu
         (SDMVPSU)
DATA-06  trial; item; value; quote; quote_type (verbatim, paraphrase, summary);
         locator; scope

SOURCES
  ClinicalTrials.gov (retrieved 29 September 2026); ACS 2019-2023 5-year tables
  B01001A and B01001B; 2023 Census Gazetteer; NHANES 2017-March 2020 (P_DEMO,
  P_BIOPRO). Published constants in CODE-01: Mitchell et al., J Am Heart Assoc 2026;
  CARS, Stern et al., J Card Fail 2024, Table 3.
