# Data engineering step: cleaning (data/test.csv -> data/test_clean.csv)

Applied after collection (county filter, impossible values, duplicates) and before enrichment. Rows are flagged in `exclude_reason`, never deleted.

| rule | definition | rows removed |
|---|---|---|
| C1 stale listing | listed > 365 days before the pull | 0 |
| C2 luxury out of scope | rent >= $8,000 | 1 |
| C3 price/size outlier | log(rent/sqft) > 3.5 robust SD from its property type's median | 0 |
| C4 too small per bed | sqft per bedroom < 150 | 0 |
| **total** | | **1** |

Typical rent per sqft used by C3 (from the training pull): apartment $2.11 (kept $0.87-$5.15), condo $1.67 (kept $0.85-$3.25), house $1.52 (kept $0.71-$3.25), townhouse $1.55 (kept $0.95-$2.52)

## Before and after

| | before | after |
|---|---|---|
| rows | 99 | 98 |
| properties | 99 | 98 |
| ZIPs | 32 | 32 |
| rent p0 | $795 | $795 |
| rent p5 | $1,300 | $1,300 |
| rent p25 | $1,825 | $1,812 |
| rent p50 | $2,450 | $2,425 |
| rent p75 | $2,900 | $2,898 |
| rent p95 | $3,509 | $3,457 |
| rent p100 | $8,500 | $4,195 |
| median $/sqft | $1.55 | $1.55 |
| median listing age (days) | 1 | 1 |

## Usable rows by property type

| type | before | after |
|---|---|---|
| house | 54 | 53 |
| townhouse | 21 | 21 |
| condo | 15 | 15 |
| apartment | 9 | 9 |
