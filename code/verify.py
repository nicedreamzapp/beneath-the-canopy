"""Re-check a candidate in every independent flight over the same spot + canopy height on top of it."""
import sys, os, subprocess, json, numpy as np, pandas as pd, laspy
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import ndimage
from pyproj import Transformer
BASE = 'https://data.ornldaac.earthdata.nasa.gov/protected/cms/LiDAR_Forest_Inventory_Brazil/data/'
inv = pd.read_csv('data/inv.csv'); cand = pd.read_csv('det2/candidates_PRIVATE.csv')
out = {}
for k in map(int, sys.argv[1:]):
    c = cand.iloc[k - 1]; lon, lat = c.lon, c.lat
    hits = inv[(inv.min_lon <= lon) & (inv.max_lon >= lon) & (inv.min_lat <= lat) & (inv.max_lat >= lat)]
    panels = []
    for _, t in hits.iterrows():
        p = f'data/laz/{t.filename}'
        if not os.path.exists(p): subprocess.run(['curl', '-s', '-n', '-L', '-c', 'data/ck', '-b', 'data/ck', '-o', p, BASE + t.filename], check=True)
        tr = Transformer.from_crs('EPSG:4326', t.srs, always_xy=True); sx, sy = tr.transform(lon, lat)
        las = laspy.read(p); X, Y, Z, C = np.asarray(las.x), np.asarray(las.y), np.asarray(las.z), np.asarray(las.classification)
        h = 250; m = (np.abs(X - sx) < h) & (np.abs(Y - sy) < h)
        if m.sum() < 1000: continue
        X, Y, Z, C = X[m] - sx + h, sy + h - Y[m], Z[m], C[m]; n = 2 * h
        def g(sel, how):
            r, cc = Y[sel].astype(int).clip(0, n - 1), X[sel].astype(int).clip(0, n - 1); k_ = r * n + cc
            if how == 'mean':
                s = np.bincount(k_, Z[sel], n * n); q = np.bincount(k_, minlength=n * n); a = np.where(q > 0, s / np.maximum(q, 1), np.nan)
            else:
                a = np.full(n * n, -np.inf); np.maximum.at(a, k_, Z[sel]); a[np.isinf(a)] = np.nan
            a = a.reshape(n, n); msk = np.isnan(a); idx = ndimage.distance_transform_edt(msk, return_distances=False, return_indices=True)
            return a[tuple(idx)], msk
        dtm, gm = g(C == 2, 'mean'); dsm, _ = g(np.ones(len(Z), bool), 'max'); dtm = ndimage.gaussian_filter(dtm, 1.5)
        rel = dtm - ndimage.uniform_filter(dtm, 41); chm = ndimage.gaussian_filter(dsm, 1) - dtm
        gd = round(float((C == 2).sum() / (4 * h * h)), 3); core = (slice(h - 80, h + 80),) * 2
        panels.append((t.filename, rel, chm, gd, round(float(np.median(chm[core])), 1)))
    if not panels: continue
    fig, ax = plt.subplots(2, len(panels), figsize=(4.2 * len(panels), 8.4), facecolor='black', squeeze=False)
    for i, (f, rel, chm, gd, ch) in enumerate(panels):
        lo, hi = np.percentile(rel, [3, 97])
        ax[0, i].imshow(rel, cmap='inferno', vmin=lo, vmax=hi); ax[0, i].set_title(f'flight {f.split("_")[2]}  ground hits {gd}/m²', color='white', fontsize=10)
        ax[1, i].imshow(chm, cmap='Greens', vmin=0, vmax=40); ax[1, i].set_title(f'canopy height, median {ch} m over feature', color='white', fontsize=10)
        for a in ax[:, i]: a.axis('off')
    fig.suptitle(f'Candidate {k}: same 500 m square, every flight that covered it (top: ground relief, bottom: canopy)', color='white')
    plt.tight_layout(); os.makedirs('viz', exist_ok=True); plt.savefig(f'viz/verify_candidate{k}.png', dpi=100, facecolor='black'); plt.close()
    out[k] = [(f, gd, ch) for f, _, _, gd, ch in panels]
    print('candidate', k, out[k], flush=True)
json.dump(out, open('det2/verify.json', 'w'), indent=1)
