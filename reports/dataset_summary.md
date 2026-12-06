# Dataset Validation & Split Summary Report

## 1. Berlin EmoDB (German Acted Emotional Speech)
- **Validation status:** PASSED
- **Total recordings:** 535
- **Missing files:** 0
- **Duplicate paths / hashes:** 0 / 0
- **Invalid audio files:** 0
- **Speaker overlaps across splits:** None (strictly speaker-disjoint)
- **Class imbalance ratio (max/min):** 2.761
- **Active speech duration after trimming (s):** {'count': 535, 'min': 1.129, 'mean': 2.633, 'max': 8.978}
- **Classes missing from 7-emotion target schema:** ['Surprise'] (EmoDB includes `Boredom` instead of `Surprise`).

### EmoDB Split & Speaker Breakdown

```text
emotion  Angry  Boredom  Disgust  Fear  Happy  Neutral  Sad  All
split                                                           
test        55       36       26    33     27       27   27  231
train       60       35       12    29     34       43   30  243
val         12       10        8     7     10        9    5   61
All        127       81       46    69     71       79   62  535
```

- **train** speakers (5): `03, 08, 09, 10, 11`
- **val** speakers (1): `13`
- **test** speakers (4): `12, 14, 15, 16`

## 2. Custom English Experimental Dataset (`data/custom_audio/`)
- **Validation status:** PASSED
- **Total recordings:** 15
- **Speaker IDs:** Not provided (`unknown` — suitable only for exploratory LOO / cross-language testing, not speaker-independent generalization claims).
- **Classes present:** {'Angry': 5, 'Happy': 5, 'Sad': 5}
- **Missing from 7-emotion target schema:** ['Neutral', 'Fear', 'Disgust', 'Surprise']
- **Active speech duration after trimming (s):** {'count': 15, 'min': 1.6, 'mean': 4.256, 'max': 9.024}

> **Note:** In `custom_audio`, `Sad` recordings (~8–9 s) are substantially longer than `Angry` and `Happy` recordings (~3–4 s), which is a potential confounding factor.