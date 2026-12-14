import json, numpy as np, rasterio
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import ndimage
from pyproj import Transformer
rep = json.load(open('det2/report.json'))
# 1. holdout chart (sites shown as A..E, no coordinates)
v = [h[1] for h in rep['holdout']]; lab = [f'Known site {chr(65+i)}' for i in range(len(v))]
fig, ax = plt.subplots(figsize=(9, 4.5), facecolor='black'); ax.set_facecolor('black')
b = ax.barh(lab[::-1], v[::-1], color=['#ffb347' if x > 99 else '#777' for x in v[::-1]])
for r, x in zip(b, v[::-1]): ax.text(x - 1, r.get_y() + r.get_height() / 2, f'{x:.1f}%', va='center', ha='right', color='black', fontsize=12, weight='bold')
ax.set_xlim(0, 100); ax.tick_params(colors='white'); [s.set_color('#444') for s in ax.spines.values()]
ax.set_xlabel('share of empty forest patches it ranked below this site', color='white')
ax.set_title('Hide one known earthwork, train on the rest: does it still find it?', color='white', fontsize=13)
plt.tight_layout(); plt.savefig('viz/06_holdout_test.png', dpi=120, facecolor='black'); plt.close()
# 1b. stricter test: hide a whole place
lp = rep['place_holdout']
fig, ax = plt.subplots(figsize=(9, 4.5), facecolor='black'); ax.set_facecolor('black')
lab = [f"{p} hidden: site {chr(65+i)}" for i, (p, s_, v_) in enumerate(lp)]; v = [x[2] for x in lp]
b = ax.barh(lab[::-1], v[::-1], color=['#ffb347' if x > 99 else '#c97f2e' if x > 90 else '#777' for x in v[::-1]])
for r, x in zip(b, v[::-1]): ax.text(x - 1, r.get_y() + r.get_height() / 2, f'{x:.1f}%', va='center', ha='right', color='black', fontsize=12, weight='bold')
ax.set_xlim(0, 100); ax.tick_params(colors='white'); [s.set_color('#444') for s in ax.spines.values()]
ax.set_xlabel('share of empty forest patches it ranked below this site', color='white')
ax.set_title('Stricter: hide a whole place, train only on the other place', color='white', fontsize=13)
plt.tight_layout(); plt.savefig('viz/07_place_holdout_test.png', dpi=120, facecolor='black'); plt.close()
print('ok')
