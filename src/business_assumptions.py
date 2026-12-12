"""Business assumptions for the conceptual inventory and promotion logic.

The dataset contains no cost, margin or lead-time information, so these
values are documented benchmark-style assumptions. Change them here and every
module, notebook and the Streamlit app picks them up.

gross_margin      : (price - unit cost) / price
holding_rate_year : annual cost of holding one unit, as a fraction of its
                    unit cost (capital, storage, insurance, obsolescence)
spoilage_per_day  : extra daily loss rate for perishables (Groceries)
"""

CATEGORY_ASSUMPTIONS = {
    "Electronics": {"gross_margin": 0.20, "holding_rate_year": 0.30, "spoilage_per_day": 0.0},
    "Clothing":    {"gross_margin": 0.50, "holding_rate_year": 0.30, "spoilage_per_day": 0.0},
    "Furniture":   {"gross_margin": 0.40, "holding_rate_year": 0.25, "spoilage_per_day": 0.0},
    "Toys":        {"gross_margin": 0.35, "holding_rate_year": 0.25, "spoilage_per_day": 0.0},
    "Groceries":   {"gross_margin": 0.25, "holding_rate_year": 0.25, "spoilage_per_day": 0.01},
}

DEFAULT_ASSUMPTIONS = {"gross_margin": 0.30, "holding_rate_year": 0.25, "spoilage_per_day": 0.0}

# Supplier lead-time scenarios evaluated in the backtest (days)
LEAD_TIME_SCENARIOS = [1, 2, 3, 5, 7]
SERVICE_LEVEL_GRID = [0.80, 0.85, 0.90, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999]

# Default supplier lead time. Backed by the data: inventory changes correlate
# most strongly with `units_ordered` placed 3 days earlier (r = 0.39, vs 0.26
# at 2 days and < 0.03 at 0-1 days), so orders arrive about 3 days later.
DEFAULT_LEAD_TIME_DAYS = 3

# Cost of running a promotion (ads, displays, staff) as a share of the
# promoted day's revenue. Without it every promotion would look free.
PROMOTION_COST_SHARE = 0.10


def assumptions_for(category: str) -> dict:
    return CATEGORY_ASSUMPTIONS.get(category, DEFAULT_ASSUMPTIONS)
