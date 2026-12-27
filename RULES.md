# Rules and limits

This file gives, in English, the definitions and the limits for success that were written down before each step of the study, the outcome of each test, and what was changed afterwards. The steps were carried out on 27 December 2026. The rules were kept in working notes and were not registered with an outside body. Results of earlier steps were known when the rules of later steps were written.

## 1. Terrain-view score

**Area.** The belt from 60° to 100° from the mean sub-Earth point. It is divided into squares of about 1.9 km, and the highest cell of each square is a candidate (3,567,238 in all). None is excluded.

**Score.** At each instant over 18.6 years, if the whole disc of Earth is visible and its lower edge is less than *X* above the skyline, the extent *h* is taken; otherwise zero. The extent is the angle of the skyline minus the highest angle of the ground within *d*₀ of the observer. The score is the mean over all instants, in degrees, with *X* = 5° and *d*₀ = 4 km. If the skyline is nearer than *d*₀, the extent is zero.

**Cells.** The Moon is divided into cells of equal area, about 100 km across. A cell has the score of its best candidate. In lists of places, a place within 50 km of a higher one is skipped.

**Trials.** *X* is drawn from 3-8° and *d*₀ from 2-6 km. In the second test the score is generalised to (time share)^*a* × (mean extent)^(1−*a*), with *a* drawn from 0.2-0.8; *a* = 0.5 orders the places as the score does.

| Limit set beforehand | Result | |
|---|---|---|
| At least 7 of the first ten places stay in the first ten, on average, when *X* and *d*₀ vary | 5.2 | not met |
| At least 5 places are in the first ten in more than half of 2000 trials with *a* free as well | 5 | met |
| Rank correlation of at least 0.8 with the 60 m model at 60 places (30 highest, 30 random) | 0.95 | met |

If any of the three was not met, no ranking was to be given, only the map. This is why the article gives no ranking.

**Earlier form.** A first form was a weighted sum of four measures: time share, extent, height difference and the shape of the skyline, each divided by its 99.9th percentile (the first plan was to use ranks; this was changed before any result was seen). It met the first limit (9.1 of 10) and missed the second (4 places). Two faults were seen in its results. A place could rank high with one extreme measure and nothing else, and one leading cell was a false tower in the LDEM_64 grid. The score above replaced it, together with the elevation model, and it was decided that no further change would follow. Code and results of the first form are in `kod/olcut/ilk_bicim`.

**Added after the results were known.** The stability of the map as a whole over 30 definitions (lowest rank correlation of cells 0.899, mean 0.969), and the score counted only above eye level.

## 2. Skylines against Apollo 17 photographs

**Photographs.** 60 mm Hasselblad frames; camera positions from Haase et al. (2019), camera 1.5 m above the ground, focal length 61.1 mm. Set A: frames from Station 2 that show Earth and terrain together. Set B: panoramas of Stations 1 to 9, for which the three angles of the camera are fitted to the skyline. Columns with an astronaut, equipment, near rocks, glare or the film edge were excluded by looking at the photographs only, before any comparison. Frames with a usable skyline over less than 40% of their width were not used.

| Limit set beforehand | Result | |
|---|---|---|
| Angle from the lower edge of Earth to the ridge wrong by at most 0.5° in every frame of set A, 59 m model | 0.08-0.20° (4 frames) | met |
| Median over frames of the RMS difference, skyline beyond 3 km, 59 m model: at most 0.3° | 0.026° (155 frames) | met |
| The same for the 237 m model of the maps: at most 0.5° | 0.026° (150 frames) | met |

**Changes after the first comparison.** The limits stayed the same. (1) Columns that had been listed wrongly for one frame were corrected. (2) Columns that differ by more than 12 pixels from the median of the 81 columns around them are dropped in all frames. (3) The 5 m LROC model was added as a third model; its gaps are filled from the 59 m model. (4) The focal length was checked by leaving it free in set B and by repeating set A with 60.0 and 61.5 mm; with 60.0 mm the largest error would be 0.51°. (5) Camera directions are tied to the photographs: frames for which the three models agree within 1° serve as anchors, their direction differences are checked by matching the strip of terrain just below the skyline between neighbouring frames, and the other frames take their direction from the anchors. In the fit the direction may move by at most 3°. Five frames that could not be tied were left out. (6) Frames are matched by exposure number, at most six frames apart; this was changed after two bad frames had been seen. The median for the 59 m model stayed the same to 0.001° through these changes, while the largest differences fell. The first comparison is kept in `kod/sinama/ilk`.

**Added after the results were known.** The camera angles are fitted on one half of the skyline and the difference is measured on the other half: 0.064° (59 m) and 0.070° (237 m). These are the values to quote.

## 3. Sunlight

**Sunlit score.** As the score above, but the Sun must be at least *E* = 90° from Earth, and only the part of the extent that receives direct sunlight is counted. A point of the terrain is sunlit if the centre of the Sun is above its own horizon, computed from the surrounding 200 km, and its slope faces the Sun. Brightness, surface colour and earthlight are left out. No list of leading places is given for this score either.

**Favourable instant.** The whole disc is visible, less than 5° above the skyline and at least half lit, and at least half of the extent is in sunlight.

| Limit set beforehand | Result | |
|---|---|---|
| Published LOLA maps of Sun and Earth visibility, 1000 random points: correlation at least 0.95, median difference at most 0.03 | 0.997 and 0.002 (Sun); 0.999 and 0.000 (Earth) | met |
| Sub-Earth and subsolar points within 0.1° of JPL Horizons | 0.035° and 0.37° | not met for the Sun; Horizons used instead, as the rule required |
| *E* 60-120°, *X* 3-8°, *d*₀ 2-6 km: rank correlation of cells at least 0.90 | 0.92 (lowest of 150) | met |
| 60 m model at the same 60 places: rank correlation at least 0.8 | 0.98 | met |
| Shadows in the Apollo 17 photographs: a random lit point brighter than a random shaded one with probability at least 0.8; no conclusion if less than 2% is in shadow | 0.1% in shadow | inconclusive |

## 4. Landing access

**Landable point.** Slope below 10° in all cells within 100 m. **Walk.** At most 2 km over slopes below 20°. **South pole.** Within 6° of the pole; Earth visible at least 25% and the Sun at least 5% of the time. These are the screening limits in Dwyer Cianciolo (2024, https://ntrs.nasa.gov/citations/20240009596), not a specification.

| Limit set beforehand | Result | |
|---|---|---|
| Position of the map of candidate regions: error at most 1 km | below 0.3 km | met |
| At least 90% of points landable on the 60 m model also pass on 5 m models (slope of the best-fitting plane within 100 m) | 99.99% of 139,311 | met |
| The 237 m and 60 m models agree at 60 places on whether a landable point is within a walk: at least 80% | 92% | met |
| Among points in the highest quarter for both sunlight and Earth visibility, the 90th percentile of the score is at least twice the median | 3.0 | met |

**Changes.** The parts of three regions beyond 6° from the pole were added to the summaries of the regions. Two measurements were added for comparison: 25,000 random landable points and 400 random squares of 20 km in the limb belt. A first run had used only one half of the polar elevation window; the slope check revealed this and the computation was repeated.

## 5. Further checks

These checks were added after the main results were known, and no limits were set for them. Code and results are in `kod/ek`.

| Question | Check | Result |
|---|---|---|
| Does the choice of the highest cell of each square shape the result? | Regular grid of about 470 m in 24 cells (ten from the highest tenth), then every 237 m cell around the 25 best points | Best scores higher by 8% (median of the ten) and 17% (the other 14); rank correlation of the cells 0.98; share of the extent above eye level 10% against 9%. The scores are lower bounds, the pattern stays |
| Are the steps fine enough? | Azimuth step of 0.125° instead of 1° at 200 places; daily Horizons positions instead of five-day PyEphem positions at 170,504 points | Score changes by about 1% at most; by 0.02° (median) |
| Is the lit part of the terrain computed correctly? | Separate routine at 20 places: exact direction of Earth at each instant, every visible piece of terrain counted by the angle it fills, ray traced towards the Sun | Correlation 0.9996, median ratio 0.985 (0.89-1.01); favourable time differs by 0.8 percentage points at most |
| Does a walk from a landable point lead to a good view? | 6000 random landable points in the limb belt below 60° latitude and 5000 near the south pole, 237 m model | Share with a score of at least 1°: 5% at the point and 17% within a walk; near the south pole 14% and 38% |
| Do the candidate regions differ from the random squares only because of model or size? | Regions computed on the 237 m model; the largest region divided into 12 squares of about 19 km | Scores differ by 0.4° at most and the comparison is unchanged; median of the 12 squares 4.1° |

**Shares of the score left in sunlight.** The article compares the best point of a cell without sunlight and the best with it. At the point with the highest *S* itself 15% instead of 16% remains over all cells, and 2% instead of 9% beyond 80° latitude. Above 60° latitude and within 30° of the central meridian, favourable instants fill 1.3% of the time at the best sunlit point of the median cell and 3.5% at most.
