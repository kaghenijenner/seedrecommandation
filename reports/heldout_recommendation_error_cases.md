# Held-out Recommendation Error Cases for Two Seen Districts

This section extends the Kalangala beans demonstration to Gulu and Mbale. Both are
**seen-district temporal cases**: earlier cases from each district remained in training,
while the displayed `2009_First` farmer cases were excluded from model fitting.

## 1. Demonstrated Recommendation: Gulu Beans Case

### Farmer and agro-ecological context

- **Case ID:** `BEA_GULU_2009_F_0094`
- **Season:** `2009_First`
- **Agro-ecological zone:** Northern Uganda farming systems
- **Seasonal rainfall:** 450.16 mm
- **Drought index:** 0.901
- **Season length:** 120 days
- **Soil:** organic_loam, pH 5.9, poor drainage
- **Elevation:** 1,200 m
- **Farmer context:** medium resources, high input access, food and market production goal

### Ranked bean-variety recommendations

| Rank | Variety | Calibrated probability | Recommendation score | Proxy outcome | Available | Data confidence |
|---:|---|---:|---:|---|---|---|
| 1 | NAROBEAN 7 | 51.8% | 0.518 | suitable | yes | high |
| 2 | NABE 14 | 51.7% | 0.517 | suitable | yes | medium |
| 3 | NABE 4 | 51.7% | 0.517 | suitable | yes | medium |

### Explanation of the leading recommendation: NAROBEAN 7

- **Positive drivers:** rainfall conditions fit the variety adaptation range | the elevation is within the variety adaptation range | the maturity period fits the season length | drought tolerance is useful for the local drought risk
- **Cautions:** No major caution was recorded.
- **Availability:** 3 licensed seed company(ies) listed nationally
- **Plain-language explanation:** This variety suits your farm because rainfall conditions fit the variety adaptation range; the elevation is within the variety adaptation range; the maturity period fits the season length; drought tolerance is useful for the local drought risk. Things to watch: no major concern was found for your conditions.

### Evaluation against the held-out proxy outcome

At the frozen 0.40 threshold, the leading variety is classified as **suitable**, while its held-out synthetic proxy outcome is **suitable**.

The classification agrees with the held-out proxy label. This is a supportive demonstration, but it is not field-trial confirmation.

---

## 2. Demonstrated Recommendation: Mbale Beans Case

### Farmer and agro-ecological context

- **Case ID:** `BEA_MBALE_2009_F_0068`
- **Season:** `2009_First`
- **Agro-ecological zone:** Eastern and Mt Elgon farming systems
- **Seasonal rainfall:** 1,389.56 mm
- **Drought index:** 0.468
- **Season length:** 120 days
- **Soil:** loam, pH 6.3, moderate drainage
- **Elevation:** 1,200 m
- **Farmer context:** high resources, high input access, food and market production goal

### Ranked bean-variety recommendations

| Rank | Variety | Calibrated probability | Recommendation score | Proxy outcome | Available | Data confidence |
|---:|---|---:|---:|---|---|---|
| 1 | NABE 15 | 65.0% | 0.650 | moderately_suitable | yes | medium |
| 2 | NABE 16 | 65.0% | 0.650 | moderately_suitable | yes | medium |
| 3 | NABE 4 | 64.9% | 0.649 | moderately_suitable | yes | medium |

### Explanation of the leading recommendation: NABE 15

- **Positive drivers:** the elevation is within the variety adaptation range | the maturity period fits the season length | input requirements match the farmer's resource level
- **Cautions:** rainfall is outside the preferred variety range
- **Availability:** 13 licensed seed company(ies) listed nationally
- **Plain-language explanation:** This variety suits your farm because the elevation is within the variety adaptation range; the maturity period fits the season length; input requirements match the farmer's resource level. Things to watch: rainfall is outside the preferred variety range.

### Evaluation against the held-out proxy outcome

At the frozen 0.40 threshold, the leading variety is classified as **suitable**, while its held-out synthetic proxy outcome is **not suitable**.

The classification does not agree with the held-out proxy label. This case is retained as transparent error analysis and shows why extension-officer oversight is still required.

---

## Comparative interpretation

The Gulu case tests ranking under high drought stress and poor drainage; the Mbale case tests
recommendation under much higher rainfall, moderate drainage, and a high-resource farmer context.
Together, they show that the artefact produces locally differentiated ranked lists and explanations,
while also exposing classification errors rather than presenting recommendations as guaranteed outcomes.

> **Claim boundary:** Suitability labels are synthetic proxies. These demonstrations show the behaviour
> of the decision-support prototype, not causal yield improvement or field effectiveness.
