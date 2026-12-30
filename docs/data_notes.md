# Data notes

Facts about the TLC yellow-taxi data found while building the panel, to keep in mind when
exploring the data and modeling (phase 2 onwards). Cleaning decisions are in
[decisions.md](decisions.md); monthly counts are in [data_quality.md](data_quality.md).

## Observed on January 2023 to August 2026

- **Timestamps are New York wall-clock time.** In all 44 months, pickups peak at 18:00 and
  bottom out at 04:00 or 05:00.
- **Vendor 7 never records a dropoff time** (dropoff = pickup on every trip). Its share
  grows from 0.03 % of trips in January 2025 to about 1.3 % in May 2026.
- **Flex-fare trips** (payment type 0) often have no recorded distance and, until at least
  November 2025, often a negative `fare_amount` with a positive total. In May 2026,
  negative fares fall to 0.35 % of trips (5.0 % in March 2025): the encoding changed, not
  the trips.
- **Reversal records** (a trip repeated with the opposite fare) peak at 1.9 % of rows in
  August 2025 and drop to about 0.3 % from April 2026, along with fewer dispute and
  no-charge records.
- **Unknown zones** (264-265) fall from 1.4 % of trips in January 2023 to about 0.2 % in
  2026.
- **Structural change in June 2026 outside Manhattan.** Vendor 1's share of pickups outside
  Manhattan and the airports falls from 15.2 % in May 2026 to 3.8 % in June, and its share
  of all trips from 19.7 % to 16.0 %. Zones with at least 100 pickups a month fall from 226
  to 211, and the share of zone-hours without any pickup rises from 39.5 % to 49.6 %. Per
  day, pickups fall by 22.5 % outside the 50 busiest zones of May but only by 0.9 % in
  those zones, which hold 90 % of the trips. Whether these trips moved to
  other services or stopped being reported is unknown; the test period of the backtest
  includes this change.
- **A reporting gap from 21 to 24 September 2023.** From midday on 21 September to the end
  of 24 September, both main vendors report about a tenth of their usual trips (2,700 and
  1,900 on the 22nd, against about 25,000 and 75,000 on a normal day), in every zone: the
  city-wide total falls to about 5,000 pickups a day. It is missing data, not missing
  demand. It only touches the training data, and through the lag features the two weeks
  after it; it is left as is.

## Exploratory analysis

From `notebooks/01_exploratory_analysis.ipynb` (figures in `docs/figures/`).

- **Trend.** Pickups per day, January to August: 101,000 in 2023, 106,000 in 2024 (+4.5 %),
  127,000 in 2025 (+19.9 %) and 121,000 in 2026 (-4.8 %). The rise of 2025 starts with
  January, when congestion pricing begins in Manhattan, but the data cannot separate it
  from other causes.
- **Who grew.** Compared with the same month a year earlier, Manhattan gains 9 to 22 % in
  every month of 2025, the airports stay within about ±7 %, and the other boroughs more
  than double (+106 to +244 %) from a small base. In 2026 the other boroughs fall back
  (-46 % in June, the change described above) and the airports lose 12 to 17 % from May.
  Models must cope with level shifts, which favours lag features over long seasonal fits.
- **Daily and weekly cycles.** On weekdays, demand climbs from 470 pickups an hour at
  04:00 to a peak of about 8,650 at 18:00. Weekends have no morning rush but busy nights:
  at 23:00 Saturday counts 7,500 pickups against 4,800 on weekdays and 2,900 on Sundays.
  The hour of the day and the day of the week must interact in the models.
- **Yearly cycle.** Demand dips in January and in July-August and peaks in May-June and
  October; September 2023 looks low because of the reporting gap above.
- **Concentration.** The 50 busiest zones of the year before the test (48 in Manhattan, plus
  JFK and LaGuardia) hold 91.8 % of pickups, and 90.2 % in the test year; 48 to 50 of them
  are in each year's own top 50. Only 1.5 % of their zone-hours have no pickup, against
  50.7 % over all zones.
- **Weather.** Compared with a typical hour (same month, weekday and hour), rain raises
  demand a little: +0.8 % in hours with light rain (under 1 mm), +1.4 % with moderate rain
  and +4.4 % with heavy rain (4 mm or more). Snow lowers it (-3.3 % on average over 471
  snowy hours), and heavy snowstorms cut a whole day: 44,000 pickups on 25 January 2026
  (20 cm of snow) and 25,800 on 23 February 2026 (13 cm), against about 120,000 on a normal
  day. Both storms fall in the test year.
