# Low Earth over lunar terrain

Code, maps and result tables for the study "Where does Earth hang low over the terrain? Topography, sunlight and landing access around the lunar limb" by Ahmet Ertuğrul Arık (Cappadocia University, [ORCID 0000-0002-7952-4311](https://orcid.org/0000-0002-7952-4311)). The manuscript has not been published yet.

Near the limb of the Moon, Earth stands close to the skyline and can be seen together with the terrain beneath it. The study computes how low Earth stands, how much distant terrain lies beneath it, how much of this remains in sunlight, and whether such places can be reached from ground where a lander could touch down. The computed skylines were tested against Apollo 17 photographs.

File names, code comments and column names of the working files are in Turkish; the tables in `tables` have English columns. [RULES.md](RULES.md) gives the definitions, the limits set before each step, the outcome of each test and all later changes.

## Maps and tables

Latitudes and longitudes are in degrees on a sphere of radius 1737.4 km, longitude from −180 to 180, east positive. Scores are in degrees. *S* is the time-averaged vertical extent of terrain farther than 4 km beneath Earth, counted while the whole disc is visible and less than 5° above the skyline. *S*<sub>sun</sub> also requires Earth to be at least half lit and counts only sunlit terrain.

| File in `tables` | Content |
|---|---|
| `cells.csv` | 1422 cells of about 100 km; each has the values of its best point |
| `candidates.csv.gz` | 3,567,238 points, the highest of each square of about 1.9 km |
| `south_pole_points.csv.gz` | 80,072 landable points near the south pole, about 1 km apart |
| `Table_1.csv` ... `Table_4.csv` | Tables of the article: tests, skyline differences, six places, nine candidate regions |

| Column | Meaning |
|---|---|
| `cell`, `cell_lat`, `cell_lon` | Number and centre of the cell |
| `lat`, `lon`, `height_m` | Position and height of the point; in `cells.csv` the point with the highest *S* |
| `S` | Terrain-view score |
| `S_eye` | Score counted only from terrain above eye level; `S_eye_lat`, `S_eye_lon`: its best point in the cell |
| `S_sun` | Sunlit score; `S_sun_lat`, `S_sun_lon`: its best point in the cell. Empty in `candidates.csv.gz` where it was not computed because the point could not exceed the best of its cell |
| `near_share` | Share of time with the whole disc visible and less than 5° above the skyline |
| `mean_extent` | Mean extent of distant terrain during that time |
| `disc_visible_share`, `earth_elevation` | Share of time with the whole disc visible; mean elevation of Earth |
| `skyline_km` | Distance of the skyline in the mean direction of Earth |
| `favourable_share` | Share of time that is favourable: whole disc visible, less than 5° above the skyline, at least half lit, at least half of the extent sunlit; in `cells.csv` at the best sunlit point |
| `walk_m` | Shortest walk to a landable point, up to 2 km; −1 if there is none, empty if not computed. In `cells.csv` from the point that gives `S_sun_walk` |
| `S_walk`, `S_sun_walk` | Best score in the cell among points within a walk of a landable point |
| `best_sunlit_point_reachable` | 1 if the best sunlit point is within a walk of a landable point |
| `x_km`, `y_km` | Position in polar stereographic projection; *y* points towards Earth |
| `slope_deg`, `within_6deg` | Slope; 1 if the point is within 6° of the pole, 0 if it belongs to a part of a candidate region farther away |
| `sun_visible_share`, `earth_visible_share` | Share of time in which any part of the Sun or of Earth is visible |

The scores are lower bounds, because only the highest cell of each square of about 1.9 km was examined; a search on a regular grid gave scores about 8% higher in high-scoring cells and 17% higher in others (see RULES.md, section 5). A score is not a measure of beauty. The order of the highest scores depends on the details of the definition, so the tables should not be used as a ranking of sites.

## Code and results

Each folder in `kod` holds the scripts of one step together with their results.

| Folder | Step | Scripts in order |
|---|---|---|
| `kod` | Common functions, download of raw data | `veri_indir.py`; `tara.py`, `yakin.py`, `bakis.py`, `sahne.py`, `adlar.py` are used by the others |
| `kod/olcut` | Elevation model, score, robustness | `kure.py`, `tablo.py`, `saglamlik.py`, `ince.py 0 3`, `ince.py 1 3`, `ince.py 2 3`, `ince.py ozet`, `harita_saglamlik.py` |
| `kod/isik` | Sunlight | `gok.py`, `tarama.py`, `ozet.py`, `zaman.py`, `duyarlilik.py`, `ince_isik.py 0 2`, `ince_isik.py 1 2`, `ince_isik.py ozet`, `denetim_harita.py`, `denetim_foto.py` (after `kod/sinama`); `yakinsama.py` checks the step sizes and takes the arguments given in the file |
| `kod/sinama` | Test against Apollo 17 photographs | `ufuk_cikar.py`, `arti.py`, `yonler.py`, `karsilastir.py`, `ozet.py`, `yarim.py` |
| `kod/yer` | Landing access, south pole | `bolgeler.py`, `kutup.py`, `kutup.py ek`, `kusak.py`, `kusak.py denetim`, `yerinde.py`, `bolge_gezi.py`, `kare20.py`, `ozet_yer.py`, `denetim_egim.py` |
| `kod/ek` | Further checks of the computation (RULES.md, section 5) | `arama.py`, `aralik.py`, `isik_ikinci.py`, `yuruyus.py`, `toplamlar.py`; each runs on its own but needs the intermediate files of the full computation |
| `kod/makale` | Additional numbers, tables and figures of the article | `goz_hizasi.py`, `kesit6.py`, `goz_ince.py`, `ek_hesap.py`, `gunes_yuk.py`, `boylam.py`, `sahneler.py e g d`, `tablolar.py`, `sekiller.py`, `tablo_en.py` |

`kod/olcut/ilk_bicim` holds the first form of the score and `kod/sinama/ilk` the first comparison with the photographs; both were superseded (see RULES.md).

## Reproducing the results

```
pip install -r requirements.txt
python -X utf8 kod/sinama/ozet.py
python -X utf8 kod/sinama/yarim.py
python -X utf8 kod/makale/boylam.py
python -X utf8 kod/makale/tablolar.py
python -X utf8 kod/makale/tablo_en.py
python -X utf8 kod/makale/sekiller.py 3 4 5 6
```

These commands run on the files in this repository, without network access. They rewrite the stored results with identical values and write Figures 3 to 6 to `figures`. `tablo_en.py` skips `candidates.csv.gz` here, because that table needs the intermediate files of the full computation. The analyses were run with Python 3.12 on Windows; the figures use the Arial font.

For the full computation, `python -X utf8 kod/veri_indir.py` downloads about 5 GB into `veri`; high-resolution windows are fetched when they are needed. Memory of 16 GB and several hours are advisable. `yer/kutup.py` and some other scripts continue from an existing output file, so `veri/yer/kutup.npz` and `kutup_ek.npz` must be removed first if they are to be computed again. `yer/bolgeler.py` needs the map in the abstract of George et al. (https://ntrs.nasa.gov/citations/20250011660): save the Word file and unpack it to `veri/yer/kaynak/lpsc`. `sahneler.py` fetches images of Earth from https://epic.gsfc.nasa.gov.

## Words used in names and columns

*aday* candidate, *ağırlık* weight, *aralık* step, *arama* search, *aydınlık* lit, *bağıntı* correlation, *biçim* shape, *boy* height difference, *boylam* longitude, *bölge* region, *çift* pair, *denetim* check, *durak* station, *düzenli* regular, *Dünya* Earth, *eğim* slope or tilt, *ek* additional, *en az* / *en yüksek* lowest / highest, *enlem* latitude, *evre* phase, *fark* difference, *gezi* walk, *göz hizası* eye level, *görünme* visibility, *Güneş* Sun, *harf* letter, *heybet* extent, *hücre* cell, *ikinci* second, *ince* fine (60 m), *inilebilir* landable, *ışık* light, *ışıklı* / *ışıksız* sunlit score / score without sunlight, *iyi zaman* favourable time, *kaba* coarse (237 m), *kabul* share of trials, *kare* frame or square, *kesit* profile, *kot* height, *kök (kok)* root mean square, *kuşak* belt, *kutup* pole, *odak* focal length, *ölçüt* criterion, *ortanca* median, *özet* summary, *pay* share, *puan* score, *saat* hour, *sağlamlık* robustness, *sahne* scene, *sınama* test, *sıra* rank, *sırt* ridge, *süre* duration, *tablo* table, *tarama* survey, *ufuk* skyline, *uzak* far, *yakınlık* near share, *yarım* half, *yatık* roll, *yer* place, *yol* path, *yön* direction, *yürüyüş* walk.

## Limits

All photographs used in the test come from one valley, where Earth stands 44° above the horizon. Beyond 60° latitude the elevation models are partly interpolated between laser tracks. Near steep slopes the 237 m model can hide or invent a near skyline. Boulders, small craters, temperature, ice, propellant and flight constraints are not considered. How people would value the views was not examined.

## Licence

Code: MIT ([LICENSE](LICENSE)). Data and documents: CC BY 4.0 ([LICENSE-DATA.md](LICENSE-DATA.md), which also lists the sources).
