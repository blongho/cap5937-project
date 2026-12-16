# Collection log: data/listings.csv

- source: RentCast API, active long-term rental listings within 25.0 mi of downtown Orlando, kept if in Orange County
- pulled on: 2026-12-16
- listings returned: 7811
- usable rows: 4164 from 3382 properties in 43 ZIPs

## Excluded by reason
- outside Orange County: 3590
- rent per sqft implausible (likely a room or typo): 12
- beds/baths missing or over 6: 11
- property type not used (Manufactured/unknown): 11
- rent missing or outside $400-$10,000: 10
- sqft outside 150-6,000: 9
- duplicate listing: 4

## Usable rows by property type
- house: 1542
- apartment: 1061
- condo: 1030
- townhouse: 531

## Usable rows by city
- Orlando: 3118
- Apopka: 375
- Winter Garden: 284
- Winter Park: 148
- Windermere: 102
- Ocoee: 62
- Maitland: 36
- Belle Isle: 10
- Mount Dora: 10
- Oakland: 6
- Gotha: 4
- Zellwood: 3
- Oak Ridge: 1
- Eatonville: 1
- Holden Heights: 1
- Orange County: 1
- Kissimmee: 1
- University: 1

## Rent
count     4164.0
mean      2172.0
std        971.0
min        695.0
25%       1550.0
50%       1950.0
75%       2576.0
max      10000.0

## Missing values in usable rows
sqft           2%
baths          0%
year_built    25%
lot_size      41%
lat            0%