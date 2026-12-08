# Collection log: data/listings.csv

- source: RentCast API, active long-term rental listings within 25.0 mi of downtown Orlando, kept if in Orange County
- pulled on: 2026-12-07
- listings returned: 7573
- usable rows: 4066 from 3338 properties in 43 ZIPs

## Excluded by reason
- outside Orange County: 3450
- rent per sqft implausible (likely a room or typo): 12
- beds/baths missing or over 6: 11
- sqft outside 150-6,000: 11
- property type not used (Manufactured/unknown): 11
- rent missing or outside $400-$10,000: 9
- duplicate listing: 3

## Usable rows by property type
- house: 1521
- apartment: 1029
- condo: 986
- townhouse: 530

## Usable rows by city
- Orlando: 3044
- Apopka: 367
- Winter Garden: 277
- Winter Park: 145
- Windermere: 96
- Ocoee: 63
- Maitland: 35
- Belle Isle: 9
- Mount Dora: 8
- Oakland: 7
- Gotha: 5
- Eatonville: 3
- Zellwood: 3
- Oak Ridge: 1
- Conway: 1
- Kissimmee: 1
- Pine Castle: 1

## Rent
count     4066.0
mean      2180.0
std        979.0
min        650.0
25%       1550.0
50%       1975.0
75%       2595.0
max      10000.0

## Missing values in usable rows
sqft           2%
baths          0%
year_built    25%
lot_size      40%
lat            0%