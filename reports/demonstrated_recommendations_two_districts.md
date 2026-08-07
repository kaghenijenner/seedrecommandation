# Demonstrated Recommendations: Tororo and Kabarole Beans Cases

This section extends the Kalangala beans example to two other represented districts. It follows
the output specified in Section 3.7.2 of `docs/INSTRUCTION.md`: ranked varieties, predicted
suitability, positive drivers, cautions, data confidence and availability.

The districts were selected from the fitted model's current bean recommendations—not from a
holdout test. The screening required the leading variety to be available, labelled suitable by
the study's proxy, and supported by at least medium data confidence. Tororo and Kabarole had the
highest leading probabilities among different agro-ecological zones.

These are therefore **illustrative fitted-model demonstrations**, comparable to the Kalangala
case. They demonstrate the recommendation interface but are not independent evidence of
generalization.

## 1. Demonstrated Recommendation: Tororo Beans Case

### Farmer and agro-ecological context

| Context variable | Value |
|---|---|
| Case ID | `BEA_TORORO_2008_S_0077` |
| Season | `2008_Second` |
| Agro-ecological zone | Eastern and Mt Elgon farming systems |
| Seasonal rainfall | 1,946.27 mm |
| Drought index | 0.211 |
| Season length | 115 days |
| Soil | Loam, pH 5.82 |
| Drainage | Moderate |
| Elevation | 1,200 m |
| Resource level | Medium |
| Input access | Medium |
| Production goal | Food and market |
| Market preference | Low |

This is a high-rainfall, low-drought-risk case with moderate drainage and a medium-resource
farmer profile.

### Ranked bean-variety recommendations

| Rank | Recommended variety | Calibrated probability | Score | Proxy class | Availability | Confidence |
|---:|---|---:|---:|---|---|---|
| 1 | **NAROBEAN 2** | **77.6%** | 0.776 | Suitable | 13 licensed companies | Medium |
| 2 | **NAROBEAN 3** | **77.6%** | 0.776 | Suitable | 5 licensed companies | Medium |
| 3 | **NAROBEAN 4C** | **77.6%** | 0.776 | Suitable | 2 licensed companies | Medium |
| 4 | **NAROBEAN 1** | **77.5%** | 0.775 | Suitable | 14 licensed companies | Medium |
| 5 | **NABE 19** | **77.5%** | 0.775 | Suitable | 9 licensed companies | Medium |
| 6 | **NAROBEAN 5C** | **77.5%** | 0.775 | Suitable | 3 licensed companies | Medium |

The first and sixth scores differ by only 0.000462, or 0.046 percentage points. As in the original
Kalangala example, the candidates should be treated as a near-tied shortlist rather than evidence
that NAROBEAN 2 has a large agronomic advantage.

### Explanation of NAROBEAN 2

**Positive drivers**

- The elevation is within the variety's adaptation range.
- The maturity period fits the 115-day season.
- Input requirements match the farmer's medium-resource profile.

**Cautionary driver**

- Rainfall is outside the variety's preferred range. Local drainage, waterlogging and disease
  pressure should be assessed before planting.

**Availability**

NAROBEAN 2 is listed through 13 licensed companies nationally, including FICA, Pearl Seeds,
Syova, Equator, NASECO and other suppliers. District-level stock and price must still be checked.

**Farmer-facing explanation**

> NAROBEAN 2 is recommended because its elevation and maturity requirements fit this Tororo case,
> and its input requirements match the farmer's resources. The rainfall level is higher than its
> preferred range, so local drainage and disease risk should be reviewed with an extension officer.

### Interpretation

The 77.6% probability is above the frozen 45% decision threshold and agrees with the fitted
synthetic suitability class. The result demonstrates a high-confidence ranked recommendation,
subject to the explicit rainfall warning and human agronomic review.

---

## 2. Demonstrated Recommendation: Kabarole Beans Case

### Farmer and agro-ecological context

| Context variable | Value |
|---|---|
| Case ID | `BEA_KABAROLE_2008_S_0135` |
| Season | `2008_Second` |
| Agro-ecological zone | Western and South Western Highlands |
| Seasonal rainfall | 1,218.47 mm |
| Drought index | 0.547 |
| Season length | 115 days |
| Soil | Organic loam, pH 6.09 |
| Drainage | Moderate |
| Elevation | 1,200 m |
| Resource level | Medium |
| Input access | Medium |
| Production goal | Food and market |
| Market preference | Medium |

Kabarole represents a different agro-ecological zone, with lower rainfall and higher drought risk
than the selected Tororo case.

### Ranked bean-variety recommendations

| Rank | Recommended variety | Calibrated probability | Score | Proxy class | Availability | Confidence |
|---:|---|---:|---:|---|---|---|
| 1 | **NABE 15** | **75.5%** | 0.755 | Suitable | 13 licensed companies | Medium |
| 2 | **NAROBEAN 2** | **75.4%** | 0.754 | Suitable | 13 licensed companies | Medium |
| 3 | **NABE 14** | **75.4%** | 0.754 | Suitable | 5 licensed companies | Medium |
| 4 | **NABE 17** | **75.4%** | 0.754 | Suitable | 15 licensed companies | Medium |
| 5 | **NABE 5** | **75.4%** | 0.754 | Suitable | 3 licensed companies | Medium |
| 6 | **NABE 4** | **75.4%** | 0.754 | Suitable | 6 licensed companies | Medium |

The first and sixth scores differ by only 0.000329, or 0.033 percentage points. Seed availability,
farmer preference and extension advice should therefore determine the final choice among this
near-tied shortlist.

### Explanation of NABE 15

**Positive drivers**

- The elevation is within the variety's adaptation range.
- The maturity period fits the 115-day season.
- Input requirements match the farmer's medium-resource profile.

**Cautionary driver**

- Rainfall is outside the preferred variety range and should be interpreted using local rainfall
  timing, drainage and disease observations.

**Availability**

NABE 15 is listed through 13 licensed companies nationally, including FICA, Pearl, Syova,
Equator, NASECO and other suppliers. This indicates comparatively broad formal-market coverage,
but not guaranteed local stock.

**Farmer-facing explanation**

> NABE 15 is recommended because its elevation and maturity requirements fit the Kabarole case,
> and its input requirements match the farmer's resources. Rainfall remains a caution, so the
> farmer should confirm local conditions and seed availability with an extension officer.

### Interpretation

The 75.5% probability exceeds the frozen 45% threshold and agrees with the fitted synthetic
suitability class. The result is a strong illustrative recommendation from the fitted model,
not a claim that the variety has been prospectively field-validated in Kabarole.

---

## Comparison with the Kalangala demonstration

| Demonstration | Zone | Leading variety | Probability | Main caution |
|---|---|---|---:|---|
| Kalangala beans | Lake Victoria Crescent and Central Uganda | Existing thesis example | As originally reported | Use the original case explanation |
| Tororo beans | Eastern and Mt Elgon farming systems | NAROBEAN 2 | 77.6% | Rainfall outside preferred range |
| Kabarole beans | Western and South Western Highlands | NABE 15 | 75.5% | Rainfall outside preferred range |

The examples show different leading varieties across three agro-ecological settings. They also
show that a high score does not remove agronomic cautions: the system presents a ranked shortlist
with reasons, limitations and availability information rather than an unconditional prescription.

## Required claim boundary

1. Tororo and Kabarole were selected because their **fitted demonstration outputs** were strong.
2. This selection must not be reported as unbiased test performance.
3. Suitability is a synthetic proxy rather than an independent field-trial outcome.
4. Supplier coverage is national and does not guarantee district-level stock or affordability.
5. The recommendations require extension-officer and farmer review before use.
