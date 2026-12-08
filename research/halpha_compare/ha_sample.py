import numpy as np
from astropy.io import fits
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy_healpix import HEALPix
P="/data/meteor_work/scratch/"
d=fits.open("/data/meteor_work/reference_halpha/lambda_halpha_fwhm06_0512.fits")[1].data.field(0).ravel().astype(np.float64)
ra,dec=np.load(P+"ha_ra.npy"),np.load(P+"ha_dec.npy")
g=SkyCoord(ra=ra.ravel()*u.deg,dec=dec.ravel()*u.deg,frame="icrs").galactic
hp=HEALPix(nside=512,order="nested")
val=hp.interpolate_bilinear_lonlat(g.l,g.b,d)
np.save(P+"ha_finkbeiner_onA.npy",val.reshape(ra.shape).astype(np.float32)); print(np.nanpercentile(val,[1,50,99]))
