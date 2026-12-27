# Licence for data and documents

The MIT License in `LICENSE` covers the scripts in `kod`.

Everything else (tables, maps, measurements, intermediate files and documents) is released under the [Creative Commons Attribution 4.0 International licence](https://creativecommons.org/licenses/by/4.0/) (CC BY 4.0), © 2026 Ahmet Ertuğrul Arık.

Sources used in these files:

- **SLDEM2015** (Barker et al., 2016, https://doi.org/10.1016/j.icarus.2015.07.039) and **LOLA gridded data** (Smith et al., 2010, https://doi.org/10.1007/s11214-009-9512-y), distributed by MIT and the Planetary Data System. All scores and visibilities. `veri/kabartma.npz` (LDEM_64 thinned to 8 points per degree) and `veri/yer/kutup_kabartma.npz` (LDEM_60S_60M thinned to 240 m) are reduced copies used as map backgrounds.
- **LOLA illumination maps** (Mazarico et al., 2011, https://doi.org/10.1016/j.icarus.2010.10.030). Values at 1000 points in `kod/isik/denetim_harita.csv`. The maps are not included.
- **5 m south polar models** (Barker et al., 2021, https://doi.org/10.1016/j.pss.2020.105119). Counts in `kod/yer/denetim_egim.json`. The models are not included.
- **LROC NAC model of the Apollo 17 site** (Henriksen et al., 2017, https://doi.org/10.1016/j.icarus.2016.05.012; NASA/GSFC/Arizona State University). Computed skylines. The model is not included.
- **Apollo 17 photographs** (NASA; scans from the Apollo Lunar Surface Journal). Skylines measured on them. The photographs are not included.
- **Camera positions of Apollo 17** (Haase et al., 2019, https://doi.org/10.1029/2018EA000408), in `kod/sinama/secim.py`.
- **JPL Horizons**. Positions of the sub-Earth and subsolar points in `veri/isik`.
- **DSCOVR EPIC** images (NASA). The Earth discs in `veri/makale/sahne_*.npz` are made from them; date and phase differ from the originals.
- **Candidate regions near the south pole** (George et al., 2026, https://ntrs.nasa.gov/citations/20250011660). Outlines in `kod/yer/bolgeler.json` were read from the map in that abstract and are not official coordinates.
- **Gazetteer of Planetary Nomenclature**, International Astronomical Union and U.S. Geological Survey. Names of nearby features.
