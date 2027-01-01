# Data, code and sources for "When prediction markets beat the forecast, and when they only seem to"

Samuel Webber, Market Calibration Atlas, December 2026. The paper answers The Argument's episode of 3 December 2026 on
prediction markets. The page: https://samueljwebber.github.io/markets-and-experts/

- `reports/whitepaper/markets-and-experts.pdf`: the paper, four pages.
- `data/close-races.csv`: 277 rows for 160 Polymarket races whose favorite was under 80% a week or a day before the
  vote, with the winner and whether the race had a recent poll.
- `data/weather-city-days.csv`: 1,584 city-days, with the chance Kalshi and NOAA's model gave the temperature range that happened.
- `data/confident-prices.csv`, `data/oil-sources.csv`, `data/oil-futures-vs-eia.json`: the Fed and data-release counts, a
  source for each oil figure, and the futures-against-EIA comparison.
- `studies/`: the scored rows behind the race and weather numbers, and two results files.

To recompute the close-race counts and the weather averages (Python with numpy and scipy):
`python reports/whitepaper/posthoc_checks.py`

The analysis was written and run with AI coding tools, and no outside researcher has reviewed it. The collection code, the
studies' scoring code, the methods written before scoring and the raw downloads are not in this folder.
