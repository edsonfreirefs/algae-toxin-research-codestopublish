"""Photoperiod (day length) used as a predictor at the stations and on the Norkyst grid."""
import math
import datetime as dt
import pandas as pd
from astral import LocationInfo
from astral.sun import daylight


def compute_photoperiod(lat, lon, date_val):
    """
    Day length (hours) at one position and date.

    Where the sun does not rise or set (polar night/day), astral raises a ValueError;
    the day length is then 0 or 24 h from the sign of latitude x solar declination.
    """
    day = pd.Timestamp(date_val).date()
    loc = LocationInfo(latitude=float(lat), longitude=float(lon))
    try:
        start, end = daylight(loc.observer, date=day)
        if end < start:
            end += dt.timedelta(days=1)
        hours = (end - start).total_seconds() / 3600
    except ValueError:
        doy = day.timetuple().tm_yday
        decl = math.radians(23.44) * math.sin(2 * math.pi * (doy - 81) / 365)
        hours = 24.0 if math.radians(float(lat)) * decl > 0 else 0.0
    return hours
