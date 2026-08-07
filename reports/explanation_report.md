# Explanation Report

Explanations are layered (proposal sec. 2.6.3): a plain-language line for farmers, agronomic drivers/cautions for extension officers, and SHAP/LIME feature attributions for technical reviewers.

## Sample recommendation

- District: Tororo
- Crop: maize
- Variety: NAROMAIZE 731
- Recommendation score: 0.817
- Model probability: 0.817
- Data confidence: medium

### 1. Plain-language (farmer)

This variety suits your farm because the elevation is within the variety adaptation range; the maturity period fits the season length; yield potential supports the farmer's production goal. Things to watch: rainfall is outside the preferred variety range; the variety may require more inputs than the farmer can access.

### 2. Agronomic (extension officer)

- Positive drivers: the elevation is within the variety adaptation range | the maturity period fits the season length | yield potential supports the farmer's production goal
- Cautions: rainfall is outside the preferred variety range | the variety may require more inputs than the farmer can access
- Seed availability: 4 licensed seed company(ies) listed nationally

### 3. Technical (SHAP / LIME)

SHAP local contributions (feature: signed contribution to suitability):

- market preference low: +0.055
- mean rainfall mm: +0.054
- drought index: +0.053
- historical first season rainfall mean mm: +0.047
- rainfall range distance mm: +0.042
- drought x index: +0.038

LIME local explanation (reason: weight toward suitability):

- drainage=moderate: +0.083
- market preference=low: +0.057
- mean rainfall mm > 846.16: +0.026
- drought index <= 0.72: +0.025
- drought x index <= 1.48: +0.020
- agro ecological zone=Eastern and Mt Elgon farming systems: +0.010
- zardi zone=Eastern: +0.009
- organic matter pct <= 22.40: +0.009

## Global drivers

See `reports/feature_importance.csv` and `reports/shap_global_summary.png` for the global SHAP feature importance across all cases.
