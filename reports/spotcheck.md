# Authenticity spot-check of the dataset

The dataset is a scrape, so before modelling I opened individual listing URLs from the
snapshot on the live portal and compared what the portal shows with what the row says.
Checked on **26 Dec 2026** in a normal browser session (no login).

| # | listing (from the snapshot) | snapshot row | live page |
|---|---|---|---|
| 1 | Mostakbal City - Future City / L'avenir, `...-136558532` | 160 m2, 3 beds, **5,200,000 EGP** | 160 sqm, 3 beds, 3 baths, **5,200,000 EGP**, 32,500 EGP/sqm, semi-finished, listed 1 day ago |
| 2 | Alexandria, Hay Sharq / Sidi Gaber / Marsoum, `...-136287711` | 127 m2, 3 beds, **4,946,396 EGP** | 127 sqm, **4,946,396 EGP**, installments, down payment 707,000 EGP, off-plan first sale |

Both rows match the live page exactly, including the odd non-round price of listing 2
(an installment-plan price rather than a round cash asking price).

What this establishes: the snapshot rows are real, current portal listings with the price and
area the portal itself shows. It does not establish that asking prices equal transaction prices;
they are asking prices, and the README states that limit.

The full download is checksummed in `data/raw/download_manifest.json`.
