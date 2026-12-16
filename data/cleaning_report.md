# Data engineering step: cleaning (data/listings.csv -> data/listings_clean.csv)

Applied after collection (county filter, impossible values, duplicates) and before enrichment. Rows are flagged in `exclude_reason`, never deleted.

| rule | definition | rows removed |
|---|---|---|
| C1 stale listing | listed > 365 days before the pull | 483 |
| C2 luxury out of scope | rent >= $8,000 | 13 |
| C3 price/size outlier | log(rent/sqft) > 3.5 robust SD from its property type's median | 48 |
| C4 too small per bed | sqft per bedroom < 150 | 0 |
| **total** | | **544** |

Typical rent per sqft used by C3 (from the training pull): apartment $2.10 (kept $0.83-$5.35), condo $1.66 (kept $0.84-$3.30), house $1.52 (kept $0.72-$3.20), townhouse $1.55 (kept $0.97-$2.48)

## Before and after

| | before | after |
|---|---|---|
| rows | 4164 | 3620 |
| properties | 3382 | 2915 |
| ZIPs | 43 | 42 |
| rent p0 | $695 | $695 |
| rent p5 | $1,142 | $1,195 |
| rent p25 | $1,550 | $1,599 |
| rent p50 | $1,950 | $2,031 |
| rent p75 | $2,576 | $2,600 |
| rent p95 | $3,751 | $3,750 |
| rent p100 | $10,000 | $7,900 |
| median $/sqft | $1.64 | $1.61 |
| median listing age (days) | 51 | 41 |

## Usable rows by property type

| type | before | after |
|---|---|---|
| house | 1542 | 1391 |
| apartment | 1061 | 747 |
| condo | 1030 | 977 |
| townhouse | 531 | 505 |
