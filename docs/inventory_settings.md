# Recommended Inventory Settings

*Use this text on the Streamlit "Inventory" page as the suggested default settings and their explanation. The figures come from `reports/inventory_settings.csv`, which `python run_pipeline.py` creates (notebook 03, section 5).*

## Recommended defaults

| Category | Service level | Overstock threshold (days of cover) | Fill rate in backtest |
|---|---|---|---|
| Electronics | 99.5% | 7 | 99.99% |
| Clothing | 99.9% | 6 | 99.95% |
| Furniture | 99.9% | 8 | 99.99% |
| Toys | 99.9% | 12 | 100.00% |
| Groceries | **90%** | 7 | 99.82% |

**Supplier lead time: 3 days** (default; users can change it in the app).

## Suggested text for the dashboard

> **Lead time: 3 days.** In the historical data, stock arrives about 3 days after an order is placed. Inventory increases line up best with orders placed 3 days earlier. Change this if your supplier delivers faster or slower.
>
> **Service level** is the chance of not running out of stock before the next delivery arrives. For non-perishable products (Electronics, Clothing, Furniture, Toys), a lost sale costs far more than holding one more unit for a day, so a very high service level (99.5–99.9%) is the cheapest choice. For **Groceries**, unsold stock spoils, so a lower level (90%) is cheaper overall.
>
> **Planned promotions matter.** Order quantities use the demand forecast for each day until the next delivery, including planned promotions and discounts. Keep the promotion plan up to date to get accurate orders.
>
> **Overstock threshold:** if stock on hand lasts longer than this many days, the product is flagged as overstocked. The threshold is the most the recommended policy would aim to hold even on busy days (95th percentile of its target level). Toys sell more unevenly, so their threshold is higher.

## Settings for other lead times

| Lead time (days) | Electronics | Clothing | Furniture | Toys | Groceries |
|---|---|---|---|---|---|
| 1 | 99.9% / 4 d | 99.9% / 4 d | 99.9% / 4 d | 99.9% / 5 d | 90% / 4 d |
| 2 | 99.5% / 6 d | 99.9% / 5 d | 99.9% / 6 d | 99.9% / 8 d | 90% / 5 d |
| **3** | **99.5% / 7 d** | **99.9% / 6 d** | **99.9% / 8 d** | **99.9% / 12 d** | **90% / 7 d** |
| 5 | 99.5% / 11 d | 99.9% / 9 d | 99.9% / 13 d | 99.9% / 18 d | 85% / 10 d |
| 7 | 99.5% / 15 d | 99.9% / 12 d | 99.9% / 17 d | 99.9% / 24 d | 85% / 13 d |

*(service level / overstock threshold in days of cover)*

## How these numbers were found

1. **Policy.** Stock is reviewed daily. The target stock level is the expected demand until a new order could arrive, plus safety stock (z × lead-time forecast error). Expected demand = today's blended forecast + **Prophet's forecast for each of the next lead-time days**, using the planned promotions and discounts. If stock on hand plus stock already ordered falls below the target, the gap is ordered.
2. **Forecast error.** The lead-time error is measured on the **validation** period (Jun–Oct 2023).
3. **Backtest.** The policy is replayed day by day on the **test** period (Oct 2023 – Jan 2024) using the blended Prophet + XGBoost forecasts and actual demand. Unmet demand is lost. Every combination of lead time (1, 2, 3, 5, 7 days) and service level (80% to 99.9%) is tried.
4. **Cost.** Holding cost (capital, storage, insurance; plus 1% per day spoilage for Groceries) plus the lost gross margin on every unit of unmet demand. The cheapest service level wins.
5. **Better forecasts → less stock.** Using Prophet's day-by-day forecasts instead of "lead time × 7-day average" cuts the lead-time forecast error from 87 to 10 units (lead time 3 days). Average stock falls from 217 to 28 units and total cost by 87%, while the fill rate rises from 99.6% to 99.9%. Without knowing the promotion plan in advance, the saving is still 45%. Weather information makes no difference.
6. **Cross-check.** The textbook newsvendor formula (lost margin ÷ (lost margin + one day of holding cost)) gives 99.7–99.9% for non-perishables and 96.9% for Groceries. This is broadly in line with the backtest. Groceries comes out lower (90%) because the more accurate forecast already prevents most stockouts.

## Assumptions (edit in `src/business_assumptions.py`)

The dataset has no cost data, so these values are assumptions, not measurements:

| Category | Gross margin | Holding cost per year (share of unit cost) | Spoilage per day |
|---|---|---|---|
| Electronics | 20% | 30% | – |
| Clothing | 50% | 30% | – |
| Furniture | 40% | 25% | – |
| Toys | 35% | 25% | – |
| Groceries | 25% | 25% | 1% |

## Limitations

- 99.9% is the highest service level tested. For non-perishables the cost curve is still falling there, so the true optimum may be slightly higher. Real constraints (shelf space, cash, supplier minimums) usually cap it at around 98–99%. The app should let users lower it.
- The data is synthetic. Results show how the method works, not real retail performance.
- Stock on hand in this data covers only about 3.7 days of demand on average, so many products show "stockout risk" on the latest day.
- In the app, the coming days' promotions and discounts are assumed to continue from today unless a plan is passed in (`future_plan`). The 87% saving needs a real promotion calendar.
