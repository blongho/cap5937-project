# Collection log: data/test.csv

- source: RentCast API, active long-term rental listings within 25.0 mi of downtown Orlando, kept if in Orange County
- pulled on: 2026-12-10
- listings returned: 832
- usable rows: 99 from 99 properties in 32 ZIPs

## Excluded by reason
- outside Orange County: 384
- already in training pull: 347
- beds/baths missing or over 6: 2

## Usable rows by property type
- house: 54
- townhouse: 21
- condo: 15
- apartment: 9

## Usable rows by city
- Orlando: 67
- Winter Garden: 17
- Apopka: 6
- Winter Park: 4
- Windermere: 3
- Maitland: 1
- Mount Dora: 1

## Rent
count      99.0
mean     2466.0
std       917.0
min       795.0
25%      1825.0
50%      2450.0
75%      2900.0
max      8500.0

## Missing values in usable rows
sqft           2%
baths          0%
year_built    27%
lot_size      38%
lat            0%