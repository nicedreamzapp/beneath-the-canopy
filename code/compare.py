import json
import numpy as np, rasterio, json
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import ndimage
from pyproj import Transformer
tr = Transformer.from_crs('EPSG:4326', '+proj=utm +zone=19 +south +ellps=GRS80 +units=m', always_xy=True)
sx, sy = tr.transform(*map(float, json.load(open('det2/report.json'))['holdout'][3][0].split(',')))  # site D, from the published dataset; h = 110; panels = []
for t, title in (('RIB_A01_2014_laz_2', '2014 flight'), ('RIB_A01_2018_LAS_4', '2018 flight'), ('RIB_A01_2018_LAS_5', '2018 flight (next tile)')):
    s = rasterio.open(f'out_2m/{t}/dtm.tif'); z = s.read(1); c, r = ~s.transform * (sx, sy); c, r = int(c), int(r)
    inside = h <= r < z.shape[0] - h and h <= c < z.shape[1] - h
    print(t, 'site inside with margin:', inside, 'shape', z.shape, 'rc', r, c)
    if inside: panels.append((title, z[r - h:r + h, c - h:c + h]))
if len(panels) >= 2:
    fig, ax = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 5.8), facecolor='black')
    for a, (title, w) in zip(ax, panels):
        sl = w - ndimage.uniform_filter(w, 31); lo, hi = np.percentile(sl, [3, 97])
        a.imshow(np.clip((sl - lo) / (hi - lo), 0, 1), cmap='inferno'); a.axis('off'); a.set_title(title, color='white', fontsize=14)
    fig.suptitle('Same 440 m square, same processing (2 m mean ground, 62 m local relief)', color='white', fontsize=12)
    plt.tight_layout(); plt.savefig('viz/12_2014_vs_2018_fair.png', dpi=110, facecolor='black'); print('saved')
