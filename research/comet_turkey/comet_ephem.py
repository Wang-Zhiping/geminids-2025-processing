"""Offline position of comet C/2023 A3 (Tsuchinshan-ATLAS): two-body orbit from osculating elements.
Elements written from memory (not fetched); checked against the plate-solved frame WZP02600 (Turkey, 2024-10-19):
the nucleus lies about 10 arcmin from the prediction. Only the motion relative to the stars is used for stacking,
which this error does not affect (about 9 arcmin/h)."""
import math
import numpy as np

Q, E, I, OM, W = 0.391439, 1.000118, math.radians(139.1112), math.radians(21.5597), math.radians(308.4921)
T_PERI_JD_TT = 2460581.2354
K = 0.01720209895


def _helio(jd_tt):
    a = Q / (E - 1); n = K / math.sqrt(a ** 3); M = n * (jd_tt - T_PERI_JD_TT)
    H = math.asinh(M / E)
    for _ in range(60):
        H -= (E * math.sinh(H) - H - M) / (E * math.cosh(H) - 1)
    nu = 2 * math.atan(math.sqrt((E + 1) / (E - 1)) * math.tanh(H / 2)); r = a * (E * math.cosh(H) - 1)
    u = W + nu
    x = r * (math.cos(OM) * math.cos(u) - math.sin(OM) * math.sin(u) * math.cos(I))
    y = r * (math.sin(OM) * math.cos(u) + math.cos(OM) * math.sin(u) * math.cos(I))
    z = r * math.sin(u) * math.sin(I)
    eps = math.radians(23.4392911)
    return np.array([x, y * math.cos(eps) - z * math.sin(eps), y * math.sin(eps) + z * math.cos(eps)]), r


def comet_radec(t_utc):
    """t_utc: naive datetime in UTC -> (ra_deg, dec_deg, delta_au, r_au), geocentric astrometric J2000.
    Without astropy, interpolates comet_ephem_table.json (made with astropy from this same function)."""
    try:
        import astropy  # noqa: F401
    except ImportError:
        return _from_table(t_utc)
    import astropy.units as u
    from astropy.time import Time
    from astropy.coordinates import get_body_barycentric
    t = Time(t_utc, scale="utc")
    Ev = get_body_barycentric("earth", t).xyz.to(u.au).value; Sv = get_body_barycentric("sun", t).xyz.to(u.au).value
    tau = 0.0
    for _ in range(3):
        p, r = _helio(t.tt.jd - tau); v = Sv + p - Ev; d = float(np.linalg.norm(v)); tau = d / 173.1446
    return math.degrees(math.atan2(v[1], v[0])) % 360, math.degrees(math.asin(v[2] / d)), d, r


_TAB = None


def _from_table(t_utc):
    import json, os
    from datetime import datetime
    global _TAB
    if _TAB is None:
        J = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "comet_ephem_table.json")))
        _TAB = [(datetime.fromisoformat(r[0]), np.array(r[1:], float)) for r in J["rows"]]
    for (t0, v0), (t1, v1) in zip(_TAB, _TAB[1:]):
        if t0 <= t_utc <= t1 and (t1 - t0).total_seconds() <= 61:
            f = (t_utc - t0).total_seconds() / (t1 - t0).total_seconds(); v = v0 + f * (v1 - v0)
            return float(v[0]), float(v[1]), float(v[2]), float(v[3])
    raise ValueError(f"{t_utc} outside comet_ephem_table.json")
