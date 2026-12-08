# listings.csv / test.csv schema (output of collect_rentcast.py, input of enrich.py)

One row per listing returned by the RentCast API, usable or not.

| column | type | notes |
| --- | --- | --- |
| listing_id | str | `rentcast_` + RentCast id |
| source | str | always `rentcast` |
| collected | date | day of the API pull |
| address, unit, city, zip, county | str | from the listing; zip is 5 digits |
| lat, lon | float | listing coordinates |
| rent | float | monthly asking rent, USD (target) |
| beds, baths, sqft, lot_size | float | studio = 0 beds; blank if not reported |
| year_built | float | blank if not reported or before 1850 (data-entry error) |
| rc_type | str | RentCast property type as returned |
| property_type | str | house / condo / townhouse / apartment |
| listed_date, days_on_market | date, int | from RentCast |
| fees_shown, monthly_fees | 0, blank | RentCast reports no fees; kept for model.py |
| group | str | one id per building (normalized street + ZIP), used for grouped cross-validation |
| exclude_reason | str | blank = usable; otherwise why the row was dropped (see collection_log.md) |

`enrich.py` keeps only usable rows and adds `dist_ucf_km`, `dist_downtown_km`,
`dist_grocery_km`, `violent_per_1000`, `property_per_1000` and `total_monthly_cost`.
