"""Story visuals for one LiDAR tile + its known earthworks. No coordinates printed on any image.
usage: visuals.py TILE_NAME (without .laz)"""
import sys, os, numpy as np, pandas as pd, pyreadr, laspy, rasterio
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from scipy import ndimage
from pyproj import Transformer
from PIL import Image
name = sys.argv[1]; OUT = f'viz/{name}'; os.makedirs(OUT, exist_ok=True)
inv = pd.read_csv('data/inv.csv').set_index('filename'); zone = inv.loc[name + '.laz', 'utmzone'][:-1]
tr = Transformer.from_crs('EPSG:4326', f'+proj=utm +zone={zone} +south +ellps=GRS80 +units=m', always_xy=True)
ew = list(pyreadr.read_r('data/zenodo/repo/ade2541-1.0.0/Database/Earthworks.rds').values())[0]
las = laspy.read(f'data/laz/{name}.laz'); X, Y, Z = np.asarray(las.x), np.asarray(las.y), np.asarray(las.z); C = np.asarray(las.classification)
R = 1.0; x0, y1 = np.floor(X.min()), np.ceil(Y.max()); nc = int((X.max() - x0) / R) + 1; nr = int((y1 - Y.min()) / R) + 1
def grid(m, how):
    c = ((X[m] - x0) / R).astype(int); r = ((y1 - Y[m]) / R).astype(int); k = r * nc + c
    if how == 'max':
        g = np.full(nr * nc, -np.inf); np.maximum.at(g, k, Z[m]); g[np.isinf(g)] = np.nan
    else:
        s = np.bincount(k, Z[m], nr * nc); n = np.bincount(k, minlength=nr * nc); g = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    g = g.reshape(nr, nc); msk = np.isnan(g)
    idx = ndimage.distance_transform_edt(msk, return_distances=False, return_indices=True); return g[tuple(idx)], ~msk
dsm, cov = grid(np.ones(len(Z), bool), 'max'); dtm, gcov = grid(C == 2, 'mean')
dtm = ndimage.gaussian_filter(dtm, 1.2); dsm = ndimage.gaussian_filter(dsm, 0.6)
ls = LightSource(azdeg=315, altdeg=35)
def shade(a, ve=3, cmap=None):
    return ls.hillshade(a, vert_exag=ve) if cmap is None else ls.shade(a, cmap=cmap, vert_exag=ve, blend_mode='soft')[..., :3]
relief = dtm - ndimage.uniform_filter(dtm, 61)
img_canopy = shade(dsm, 1, plt.cm.Greens_r); img_ground = shade(dtm, 6, plt.cm.YlOrBr_r)
lo, hi = np.percentile(relief[cov], [3, 97]); img_relief = plt.cm.inferno(np.clip((relief - lo) / (hi - lo), 0, 1))[..., :3]
covm = ndimage.binary_erosion(cov, iterations=5)[..., None]
def save(a, p):
    Image.fromarray((np.clip(a, 0, 1) * covm * 255).astype('uint8')).save(p)
save(img_canopy, f'{OUT}/01_canopy.png'); save(img_ground, f'{OUT}/02_bare_earth.png'); save(img_relief, f'{OUT}/03_local_relief.png')
# forest-peel GIF: canopy -> bare earth -> relief
frames = []
for a, b in ((img_canopy, img_ground), (img_ground, img_relief)):
    for t in np.r_[np.zeros(8), np.linspace(0, 1, 20)]:
        f = (a * (1 - t) + b * t) * covm; frames.append(Image.fromarray((f * 255).astype('uint8')).resize((600, int(600 * nr / nc))))
frames += [frames[-1]] * 15
frames[0].save(f'{OUT}/04_forest_peel.gif', save_all=True, append_images=frames[1:], duration=70, loop=0)
# per-site close-ups, 3D spin, and a slice through the trees
sites = [tr.transform(lo_, la_) for lo_, la_ in zip(ew[ew.Database == 'TREES/INPE'].Longitude, ew[ew.Database == 'TREES/INPE'].Latitude)]
k = 0
for sx, sy in sites:
    c, r = int((sx - x0) / R), int((y1 - sy) / R); h = 220
    if not (h <= r < nr - h and h <= c < nc - h) or cov[r - h:r + h, c - h:c + h].mean() < 0.9: continue
    k += 1; d = dtm[r - h:r + h, c - h:c + h]; rl = relief[r - h:r + h, c - h:c + h]
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.3), facecolor='black')
    for a_, im, t in zip(ax, (img_canopy, img_ground, img_relief), ('What a plane sees: forest canopy', 'Lasers through the leaves: bare ground', 'Local relief: the earthwork')):
        a_.imshow(im[r - h:r + h, c - h:c + h]); a_.set_title(t, color='white', fontsize=13); a_.axis('off')
    ax[2].plot([20, 120], [2 * h - 20] * 2, color='white', lw=3); ax[2].text(70, 2 * h - 30, '100 m', color='white', ha='center')
    plt.tight_layout(); plt.savefig(f'{OUT}/site{k}_reveal.png', dpi=110, facecolor='black'); plt.close()
    # 3D spin
    ds = d[::3, ::3]; yy, xx = np.mgrid[0:ds.shape[0], 0:ds.shape[1]] * 3.0; spin = []
    rgb = plt.cm.inferno(np.clip((rl[::3, ::3] - lo) / (hi - lo), 0, 1))
    for az in range(0, 360, 6):
        fig = plt.figure(figsize=(6, 5), facecolor='black'); a3 = fig.add_subplot(111, projection='3d', facecolor='black')
        a3.plot_surface(xx, yy, (ds - ds.min()) * 8, facecolors=rgb, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
        a3.view_init(38, az); a3.set_axis_off(); a3.set_box_aspect((1, 1, 0.25)); fig.subplots_adjust(0, 0, 1, 1)
        fig.canvas.draw(); spin.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])); plt.close(fig)
    spin[0].save(f'{OUT}/site{k}_3d_spin.gif', save_all=True, append_images=spin[1:], duration=80, loop=0)
    # slice: every laser return in a 6 m strip through the site
    m = (np.abs(Y - sy) < 3) & (np.abs(X - sx) < h)
    fig, a_ = plt.subplots(figsize=(14, 4), facecolor='black'); a_.set_facecolor('black')
    a_.scatter(X[m & (C != 2)] - sx, Z[m & (C != 2)], s=0.4, c='#3fae4a', label='leaves and branches')
    a_.scatter(X[m & (C == 2)] - sx, Z[m & (C == 2)], s=1.5, c='#ffb347', label='ground hits')
    a_.set_xlabel('metres along the slice', color='white'); a_.set_ylabel('height (m)', color='white'); a_.tick_params(colors='white')
    a_.legend(facecolor='black', labelcolor='white', loc='upper right'); a_.set_title('A side view through the forest: the ditch hides under 30 m of trees', color='white')
    plt.tight_layout(); plt.savefig(f'{OUT}/site{k}_slice.png', dpi=110, facecolor='black'); plt.close()
print('VIZ DONE', name, 'sites:', k)
