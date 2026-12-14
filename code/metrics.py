"""Every number quoted in the README comes from this file's output (metrics.json)."""
import json, glob, os, sys, numpy as np, pandas as pd, laspy, rasterio, pyreadr, platform
from pyproj import Transformer
M = {}
def laz_stats(f):
    las = laspy.read(f); x, y = np.asarray(las.x), np.asarray(las.y); c = np.asarray(las.classification)
    cells = np.unique(((x - x.min()) // 2).astype(np.int64) * 100000 + ((y - y.min()) // 2).astype(np.int64))
    area = len(cells) * 4.0
    return dict(points=int(len(x)), ground_points=int((c == 2).sum()), area_m2=area,
                pts_per_m2=round(len(x) / area, 2), ground_per_m2=round((c == 2).sum() / area, 3))
# 1. pulse density, same forest flown in 2014 and 2018
M['density_2014_vs_2018'] = json.load(open('metrics.json'))['density_2014_vs_2018'] if os.path.exists('metrics.json') else {os.path.basename(f): laz_stats(f) for f in sorted(glob.glob('data/laz/RIB_A01_201[48]*.laz'))}
# 2. training area actually scanned
TR = ('RIB_A01_2014', 'BON_A01_2013', 'HUM_A01_2013')
cov = 0.0
for d in glob.glob('out_2m/*/coverage.tif'):
    if os.path.basename(os.path.dirname(d)).startswith(TR): cov += float((rasterio.open(d).read(1) > 0.5).sum()) * 4
M['training_tiles_area_km2'] = round(cov / 1e6, 2)
rep = json.load(open('det/report.json')); M['round1'] = rep
# 3. spacing between the known sites used for training (no coordinates stored)
ew = list(pyreadr.read_r('data/zenodo/repo/ade2541-1.0.0/Database/Earthworks.rds').values())[0]
tr = Transformer.from_crs('EPSG:4326', '+proj=utm +zone=19 +south +ellps=GRS80 +units=m', always_xy=True)
xy = [tr.transform(*map(float, s.split(','))) for s, _ in rep['holdout']]
M['known_site_spacing_m'] = [[round(float(np.hypot(a[0] - b[0], a[1] - b[1]))) for b in xy] for a in xy]
M['known_sites_total_in_db'] = int(len(ew)); M['known_sites_precise_lidar'] = int((ew.Database == 'TREES/INPE').sum())
# 4. canopy height over site 1 (the square)
las = laspy.read('data/laz/RIB_A01_2014_laz_2.laz'); x, y, z, c = np.asarray(las.x), np.asarray(las.y), np.asarray(las.z), np.asarray(las.classification)
sx, sy = tr.transform(*map(float, rep['holdout'][3][0].split(',')))
m = (np.abs(x - sx) < 220) & (np.abs(y - sy) < 220)
M['site1_canopy_height_p95_m'] = round(float(np.percentile(z[m & (c != 2)], 95) - np.median(z[m & (c == 2)])), 1)
M['site1_canopy_height_max_m'] = round(float(z[m & (c != 2)].max() - np.median(z[m & (c == 2)])), 1)
if os.path.exists('det2/report.json'):
    r2 = json.load(open('det2/report.json')); M['round2'] = r2
    a = 0.0
    for t in r2['scan_tiles']:
        f = f'out_2m/{t}/coverage.tif'
        if os.path.exists(f): a += float((rasterio.open(f).read(1) > 0.5).sum()) * 4
    M['round2_scan_area_km2'] = round(a / 1e6, 2); M['round2_scan_tiles'] = len(r2['scan_tiles'])
    sc = pd.read_csv('det2/all_scores_PRIVATE.csv'); new = sc[~sc.tile.str.startswith(TR)]
    M['round2_patches_scored_new_ground'] = int(len(new)); M['round2_patches_scored_total'] = int(len(sc))
    M['verify'] = json.load(open('det2/verify.json')) if os.path.exists('det2/verify.json') else None
import torch, timm, sklearn
M['software'] = dict(python=platform.python_version(), torch=torch.__version__, timm=timm.__version__, sklearn=sklearn.__version__,
                     laspy=laspy.__version__, rasterio=rasterio.__version__, model='vit_small_patch14_dinov2.lvd142m')
json.dump(M, open('metrics.json', 'w'), indent=1)
d = M['density_2014_vs_2018']
for yr in ('2014', '2018'):
    v = [s['ground_per_m2'] for k, s in d.items() if f'_{yr}_' in k]; print(yr, 'tiles', len(v), 'median ground hits per m2', np.median(v) if v else None)
print({k: v for k, v in M.items() if k not in ('density_2014_vs_2018', 'round1', 'round2')})
