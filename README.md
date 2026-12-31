# FieldFriction Lab

**Find the field. Test the wording.** A privacy-first, local ML evidence studio for university, nonprofit and grant-form editors who want to investigate which structural form variants might deserve a controlled usability test.

![Actual desktop preview](docs/desktop.png)

> **Release status:** verified local source archive, ready for a static Vercel release after repository creation is available. No live URL or public GitHub repository has been provisioned yet. No paid services, accounts or credentials are needed.

### The problem

A registration or scholarship form may have high validation friction, but collecting individual form submissions or installing a tracking SDK can be inappropriate. FieldFriction uses counts that editors already possess in an anonymized, explicitly approved aggregate table: for example, how many attempts at a given field variant encountered at least one field-validation error. It fits a predictive model on earlier cohorts, tests it on untouched later cohorts, and helps editors design a targeted usability experiment without reading applicant data.

### Audience

- Campus clubs and university programme editors preparing registration forms or application workflows.
- Small nonprofit or grant-form teams with aggregate counts and limited analytics infrastructure.
- ML learners practising grouped Bernoulli likelihood, leakage prevention, baseline comparison and uncertainty communication.

It does **not** build a form, monitor visits, rewrite microcopy, interpret eligibility or predict an individual's likelihood of completing a form. It is not a synonym for accessibility certification, conversion optimization, or an automatic causal experiment.

### Distinctive workflow

1. Open the fictional demo or import local aggregate CSV.
2. Validate exact schema, cohort dates, anonymous identifiers and minimum counts.
3. Fit regularised binomial logistic regression using earlier cohort dates.
4. Use the next dates for a calibration residual envelope and later dates for untouched evaluation.
5. Compare predicted error rates, intercept-only baseline, calibration envelope coverage, and signed standardized coefficients.
6. Select a reference row and change one or more structural features. The workbench warns about extrapolation, invalid inputs and non-wording changes; it never recommends changing eligibility policy.
7. Export a local JSON evidence package and design an actual randomized human test. No form is edited or connected.

FieldFriction does not claim world-first novelty. Adjacent products already offer field-level analytics and testing; e.g. [Zuko's form optimization guide](https://www.zuko.io/using-data-to-optimize-forms-white-paper) and [Varly's form analytics documentation](https://varly.ai/help/forms). The product hypothesis here combines an offline, aggregate-only fit with whole-cohort temporal separation, a transparent baseline, scenario structures, and a human-test handoff. It does not prove that no similar workflow exists.

## Preview

| Evidence workbench | Candidate hypothesis |
|---|---|
| ![Actual desktop model evidence](docs/evaluation.png) | ![Actual desktop what-if mode](docs/experiment.png) |

[Mobile full-page preview](docs/mobile.png) · [First-run onboarding](docs/onboarding.png)

## Architecture

![FieldFriction local evidence pipeline](docs/architecture.svg)

The browser is the execution environment. The front end is plain HTML/CSS/JS modules, with no runtime dependencies, no tracking SDK, and no external inference. `model.js` performs deterministic input validation, fit, split, metrics, and inference; `app.js` renders charts, controls and JSON evidence; `sw.js` caches only the application shell in a same-origin PWA cache. The guide's one-time flag is the only app localStorage key. Uploaded rows and fitted model remain in page memory and disappear on refresh; the demo is regenerated. Downloads are explicit browser actions.

## Data contract

Download **CSV template** in the app. It is a populated fictional template with the correct schema. Replace its values with independently approved aggregate records; never append free text or personal identifiers. One row represents one anonymized field and wording variant within one cohort date.

| Column | Meaning | Allowed |
|---|---|---|
| cohort | Date of aggregation | YYYY-MM-DD; whole dates stay together |
| field | Anonymous field code | ASCII code beginning with a letter, 1–40 characters, letters/numbers/underscore/hyphen |
| variant | Anonymous wording-variant code | Same constraints |
| required | Required field | 0/1 |
| word_count | Help-text word count | integer 0–100 |
| example | Example shown | 0/1 |
| inline_hint | Inline hint shown | 0/1 |
| strict_format | Strict format validation | 0/1 |
| step | Position in multi-step form | integer 1–20 |
| mobile_share | Percentage of attempts on mobile | 0–100 |
| attempts | Number of field attempts with known outcome | integer 25–1,000,000 |
| errors | Attempts with at least one field error | integer ≥5; attempts−errors ≥5 |

Use one binary outcome per attempt and identical measurement definitions across cohorts. Do not count all repeated validation events as separate error attempts. The duplicate key is cohort + field + variant. At least 12 rows, five distinct cohort dates, eight fit rows and two rows in each later partition are required. File maximum 1.5 MB / 5,000 rows. Suppress or combine small cells upstream where appropriate; the app rejects privacy-minimum violations, including zero-error groups. This can induce selection bias; the filter is not a formal k-anonymity or differential privacy guarantee. Avoid sensitive field labels and all individual-level identifiers. The app cannot tell whether someone has disguised a personal identifier as a valid code.

### Model and evaluation

For row i, with attempts nᵢ, error attempts yᵢ and standardized structural feature vector xᵢ:

- pᵢ = sigmoid(β₀ + βᵀxᵢ)
- Minimize the summed grouped negative binomial log-likelihood (omitting the constant combinatorial term), normalized by total attempts, plus L2 penalty on non-intercept weights (λ=.008).
- Fixed full-batch gradient descent: 1,100 iterations, learning rate .28. Weighted means/standard deviations use only fitting rows.
- Chronological partitions use approximately 60% / 20% / 20% whole **dates**, not random attempts. Chronological split prevents mixing outcomes from the same date, although the same field or variant may recur across dates. No model tuning uses holdout outcomes.
- Baseline is the smoothed aggregate training error proportion, constant for every test row.
- Brier and log loss are computed from aggregate Bernoulli outcomes and attempt-weighted; cohort MAE is the weighted absolute predicted-vs-observed gap.
- The envelope uses the 90th percentile absolute cohort residual on calibration rows (unweighted per row), then displays the fraction of held-out rows inside that envelope. It is **not** a confidence interval, a guaranteed prediction interval, or formal conformal inference. Displayed rates are observational conditional predictions, not causal effects.

### Reproducible synthetic example

Seed 137 generates 120 rows (10 weekly dates, 6 fictional fields, 2 variants) and 18,270 attempts. Outcomes are seeded pseudorandom Bernoulli draws from a deliberately constructed logistic relationship and limited to minimum outcome-cell counts. This is not actual student or beneficiary data.

| Partition | Aggregate rows | Dates |
|---|---:|---|
| Training | 72 | 6 |
| Calibration | 24 | 2 |
| Untouched test | 24 | 2 |

| Test metric | Learned model | Constant baseline |
|---|---:|---:|
| Brier | 0.1930 | 0.2280 |
| Log loss | 0.5677 | 0.6493 |
| Attempt-weighted cohort MAE | 4.60 percentage points | — |
| Calibration envelope | ±5.91 percentage points | — |
| Held-out row coverage | 66.7% | — |

The comparatively low empirical band coverage is exposed deliberately and is a warning not to treat the displayed band as a reliable confidence interval. Synthetic model performance **does not establish real-world accuracy or improvement**. Data shift, clustered repeat participants, selection, omitted confounders and changed wording semantics can make estimates unreliable. A range check only detects feature-by-feature excursions, not unusual feature combinations. Missing data must be resolved upstream. No individual profiling, sensitive attributes, or eligibility decisions; use only approved aggregate counts for human-reviewed usability testing.

## Run locally

Node 22+ and Python 3.10+ are sufficient; no npm dependencies.

```sh
npm test
npm run build
npm start
```

Open http://localhost:8097 in a modern browser. Serve over localhost or HTTPS (service workers require a secure context). Installation depends on browser and platform; use browser install or Add to Home Screen. Offline support requires first successful loading and cache activation. Physical-device installation, Safari/Firefox and hosting verification remain outstanding.

To repeat local browser QA, install the optional Python Playwright package and browser via permitted normal instructions, then point `CHROMIUM_PATH` to a compatible Chromium executable:

```sh
npm run build
CHROMIUM_PATH=/path/to/chromium python tests/browser.py
```

The script launches its own local HTTP server on port 18877, tests the app entry point, captures real browser images into `docs/`, and records checks in `docs/browser-qa.json`. It uses only synthetic data. Release verified on Chromium 158; the explicit executable path is configurable. PWA cached-shell offline reload & genuine local inference were tested, not physical app installation.

### Verification

- 16 model/validation tests: deterministic data, strict schema, privacy counts, invalid dates/values, duplicate key, proper partition, leakage test, label reversal, true learned model and baseline, weighted metric math and extrapolation.
- 35 Chromium checks: first-run onboarding, actual fit and held-out plot, candidate change/reset, policy guard, valid/invalid CSV import, stale-model invalidation, JSON and template downloads, offline reload and inference, 390 px no-overflow, mobile guide/install fallback, no page errors or off-origin requests.
- Static build verified. Actual screenshots, architecture and test script supplied. No real cohort data or public deployment validation performed.

## Release

Static Vercel configuration is included (`npm run build`, `dist` output). It sets content-type, referrer, capability and CSP headers. Review and verify signed-out live behavior after creating the public repository and deploying normally. Do not use a paid plan simply to publish. No live link yet.

## File map

```
public/       app, ML model, styles, logo, icons, manifest, offline worker
tests/        Node model tests and genuine Chromium browser suite
docs/         architecture SVG, actual UI previews, recorded browser QA
build.mjs     dependency-free static build
vercel.json   static deployment settings and headers
```
