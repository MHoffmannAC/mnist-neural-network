"""NFL calendar shared by the data pages and the time-series pages."""

import datetime

import numpy as np
import pandas as pd

# (draft, preseason start, regular season start, postseason start, Super Bowl)
# fmt: off
NFL_SCHEDULE = [
    ("2009-04-25", "2009-08-13", "2009-09-10", "2010-01-09", "2010-02-07"),
    ("2010-04-22", "2010-08-12", "2010-09-09", "2011-01-08", "2011-02-06"),
    ("2011-04-28", "2011-08-11", "2011-09-08", "2012-01-07", "2012-02-05"),
    ("2012-04-26", "2012-08-09", "2012-09-05", "2013-01-05", "2013-02-03"),
    ("2013-04-25", "2013-08-08", "2013-09-05", "2014-01-04", "2014-02-02"),
    ("2014-05-08", "2014-08-07", "2014-09-04", "2015-01-03", "2015-02-01"),
    ("2015-04-30", "2015-08-06", "2015-09-10", "2016-01-09", "2016-02-07"),
    ("2016-04-28", "2016-08-04", "2016-09-08", "2017-01-07", "2017-02-05"),
    ("2017-04-27", "2017-08-03", "2017-09-07", "2018-01-06", "2018-02-04"),
    ("2018-04-26", "2018-08-02", "2018-09-06", "2019-01-05", "2019-02-03"),
    ("2019-04-25", "2019-08-01", "2019-09-05", "2020-01-04", "2020-02-02"),
    ("2020-04-23", "2020-07-30", "2020-09-10", "2021-01-09", "2021-02-07"),
    ("2021-04-29", "2021-07-29", "2021-09-09", "2022-01-15", "2022-02-13"),
    ("2022-04-28", "2022-07-28", "2022-09-08", "2023-01-14", "2023-02-12"),
    ("2023-04-27", "2023-07-27", "2023-09-07", "2024-01-13", "2024-02-11"),
    ("2024-04-25", "2024-07-25", "2024-09-05", "2025-01-11", "2025-02-09"),
    ("2025-04-24", "2025-07-31", "2025-09-04", "2026-01-10", "2026-02-08"),
    ("2026-04-23", "2026-08-06", "2026-09-10", "2027-01-16", "2027-02-14"),
    ("2027-04-29", "2027-08-05", "2027-09-09", "2028-01-15", "2028-02-13"),
]
# fmt: on

SB_ROMANS = {
    2010: "XLIV",
    2011: "XLV",
    2012: "XLVI",
    2013: "XLVII",
    2014: "XLVIII",
    2015: "XLIX",
    2016: "50",
    2017: "LI",
    2018: "LII",
    2019: "LIII",
    2020: "LIV",
    2021: "LV",
    2022: "LVI",
    2023: "LVII",
    2024: "LVIII",
    2025: "LIX",
    2026: "LX",
    2027: "LXI",
    2028: "LXII",
}

DRAFT_DATES = [s[0] for s in NFL_SCHEDULE]
SB_DATES = [s[4] for s in NFL_SCHEDULE]

# (preseason start, regular season start, postseason start, Super Bowl)
SCHEDULE_RANGES = [
    (
        pd.Timestamp(pre).date(),
        pd.Timestamp(reg).date(),
        pd.Timestamp(post).date(),
        pd.Timestamp(sb).date(),
    )
    for _, pre, reg, post, sb in NFL_SCHEDULE
]

# Month-based approximation for dates beyond the known schedule (forecasts)
AUGUST = 8
REGULAR_SEASON_MONTHS = [9, 10, 11, 12]
POSTSEASON_MONTHS = [1, 2]


def get_detailed_season_flags(
    dates: pd.Series,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return boolean arrays (is_pre, is_reg, is_post) for a series of dates.

    Uses the official schedule where known and approximates seasons by month
    for dates after the last scheduled Super Bowl.
    """
    date_series = pd.to_datetime(dates)
    date_objs = date_series.dt.date
    is_pre = np.zeros(len(dates), dtype=bool)
    is_reg = np.zeros(len(dates), dtype=bool)
    is_post = np.zeros(len(dates), dtype=bool)

    for pre_start, reg_start, post_start, sb_end in SCHEDULE_RANGES:
        is_pre |= ((date_objs >= pre_start) & (date_objs < reg_start)).to_numpy()
        is_reg |= ((date_objs >= reg_start) & (date_objs < post_start)).to_numpy()
        is_post |= ((date_objs >= post_start) & (date_objs <= sb_end)).to_numpy()

    future_mask = (date_objs > SCHEDULE_RANGES[-1][3]).to_numpy()
    if future_mask.any():
        months = date_series[future_mask].dt.month
        is_pre[future_mask] = months == AUGUST
        is_reg[future_mask] = months.isin(REGULAR_SEASON_MONTHS)
        is_post[future_mask] = months.isin(POSTSEASON_MONTHS)

    return is_pre, is_reg, is_post


def get_phase_labels(dates: pd.Series) -> np.ndarray:
    """Label each date as Preseason / Regular Season / Postseason / Off-season."""
    is_pre, is_reg, is_post = get_detailed_season_flags(dates)
    return np.select(
        [is_reg, is_post, is_pre],
        ["Regular Season", "Postseason", "Preseason"],
        default="Off-season",
    )


def get_nfl_season_year(dates: pd.Series) -> np.ndarray:
    """Assign each date to the NFL league year that starts with that year's draft."""
    date_objs = pd.to_datetime(dates).dt.date
    season_years = np.zeros(len(dates), dtype=int)
    draft_dates = [pd.Timestamp(d).date() for d in DRAFT_DATES]

    for i, start_date in enumerate(draft_dates):
        end_date = (
            draft_dates[i + 1]
            if i < len(draft_dates) - 1
            else datetime.date(2035, 1, 1)
        )
        mask = (date_objs >= start_date) & (date_objs < end_date)
        season_years[mask.to_numpy()] = start_date.year

    season_years[(date_objs < draft_dates[0]).to_numpy()] = draft_dates[0].year - 1
    return season_years
