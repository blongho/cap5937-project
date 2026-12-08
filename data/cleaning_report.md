# Data engineering step: cleaning (data/listings.csv -> data/listings_clean.csv)

Applied after collection (county filter, impossible values, duplicates) and before enrichment. Rows are flagged in `exclude_reason`, never deleted.

| rule | definition | rows removed |
|---|---|---|
| C1 stale listing | listed > 365 days before the pull | 452 |
| C2 luxury out of scope | rent >= $8,000 | 14 |
| C3 price/size outlier | log(rent/sqft) > 3.5 robust SD from its property type's median | 57 |
| C4 too small per bed | sqft per bedroom < 150 | 0 |
| **total** | | **523** |

Typical rent per sqft used by C3 (from the training pull): apartment $2.11 (kept $0.87-$5.15), condo $1.67 (kept $0.85-$3.25), house $1.52 (kept $0.71-$3.25), townhouse $1.55 (kept $0.95-$2.52)

## Before and after

| | before | after |
|---|---|---|
| rows | 4066 | 3543 |
| properties | 3338 | 2880 |
| ZIPs | 43 | 42 |
| rent p0 | $650 | $650 |
| rent p5 | $1,144 | $1,195 |
| rent p25 | $1,550 | $1,595 |
| rent p50 | $1,975 | $2,050 |
| rent p75 | $2,595 | $2,600 |
| rent p95 | $3,751 | $3,750 |
| rent p100 | $10,000 | $7,900 |
| median $/sqft | $1.65 | $1.62 |
| median listing age (days) | 49 | 39 |

## Usable rows by property type

| type | before | after |
|---|---|---|
| house | 1521 | 1375 |
| apartment | 1029 | 728 |
| condo | 986 | 935 |
| townhouse | 530 | 505 |
