"""Module 1: LAZ point cloud -> bare-earth DTM -> archaeology terrain stack.
Layers: DTM, SLRM (local relief), SVF (sky-view), positive & negative openness, multi-hillshade.
Usage: terrain_stack.py out_dir tile1.laz [tile2.laz ...]   (all tiles merged into one mosaic)
"""
import sys, os, json, numpy as np, laspy, rasterio
from rasterio.transform import from_origin
from scipy import ndimage

RES = float(os.environ.get('RES', '1.0'))  # metres per pixel

def load_ground(paths):
    xs, ys, zs, crs = [], [], [], None
    for p in paths:
        las = laspy.read(p)
        cls = np.asarray(las.classification)
        m = cls == 2
        if m.sum() < 1000:              # unclassified tile: fall back to lowest returns
            m = np.ones(len(cls), bool)
        xs.append(np.asarray(las.x)[m]); ys.append(np.asarray(las.y)[m]); zs.append(np.asarray(las.z)[m])
        if crs is None:
            try: crs = las.header.parse_crs()
            except Exception: crs = None
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(zs), crs, bool(m.sum() >= 1000)

def grid_min(x, y, z):
    x0, y1 = np.floor(x.min()), np.ceil(y.max())
    nc = int(np.ceil((x.max() - x0) / RES)) + 1; nr = int(np.ceil((y1 - y.min()) / RES)) + 1
    c = ((x - x0) / RES).astype(int); r = ((y1 - y) / RES).astype(int)
    k = r * nc + c
    if os.environ.get('AGG', 'min') == 'mean':   # classified ground: mean is far less speckled
        sm = np.bincount(k, z, nr * nc); n = np.bincount(k, minlength=nr * nc)
        g = np.where(n > 0, sm / np.maximum(n, 1), np.nan).reshape(nr, nc)
        return g, from_origin(x0, y1, RES, RES)
    g = np.full(nr * nc, np.inf); np.minimum.at(g, k, z)
    g = g.reshape(nr, nc); g[np.isinf(g)] = np.nan
    return g, from_origin(x0, y1, RES, RES)

def fill_gaps(g):
    m = np.isnan(g)
    if not m.any(): return g
    idx = ndimage.distance_transform_edt(m, return_distances=False, return_indices=True)
    f = g[tuple(idx)]
    return ndimage.gaussian_filter(f, 1) * m + np.nan_to_num(g) * ~m

def despike(g, classified):
    if classified: return g
    # crude ground filter for unclassified data: morphological opening removes canopy
    return np.minimum(g, ndimage.grey_opening(g, size=(15, 15)) + 0.5)

def slrm(d, r=20):
    return d - ndimage.uniform_filter(d, size=2 * r + 1)

def horizon_angles(d, radius_m=10, ndir=16):
    """max elevation angle (up) and min (down) per direction, out to radius."""
    steps = int(radius_m / RES); ups, downs = [], []
    for k in range(ndir):
        a = 2 * np.pi * k / ndir; dx, dy = np.cos(a), np.sin(a)
        up = np.full(d.shape, -np.pi / 2); dn = np.full(d.shape, np.pi / 2)
        for s in range(1, steps + 1):
            sh = ndimage.shift(d, (-dy * s, -dx * s), order=1, mode='nearest')
            ang = np.arctan((sh - d) / (s * RES))
            up = np.maximum(up, ang); dn = np.minimum(dn, ang)
        ups.append(up); downs.append(dn)
    return np.array(ups), np.array(downs)

def hillshade(d, az, alt=35):
    gy, gx = np.gradient(d, RES)
    slope = np.arctan(np.hypot(gx, gy)); aspect = np.arctan2(-gx, gy)
    az, alt = np.radians(360 - az + 90), np.radians(alt)
    return np.clip(np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect), 0, 1)

def save(path, arr, tf, crs):
    with rasterio.open(path, 'w', driver='GTiff', height=arr.shape[0], width=arr.shape[1], count=1,
                       dtype='float32', crs=crs, transform=tf, compress='deflate') as o:
        o.write(arr.astype('float32'), 1)

def to_png(path, arr, lo=2, hi=98):
    from PIL import Image
    a, b = np.nanpercentile(arr, [lo, hi]); v = np.clip((arr - a) / (b - a + 1e-9), 0, 1)
    Image.fromarray((v * 255).astype('uint8')).save(path)

def main():
    out, paths = sys.argv[1], sys.argv[2:]; os.makedirs(out, exist_ok=True)
    x, y, z, crs, classified = load_ground(paths)
    g, tf = grid_min(x, y, z)
    cov = ndimage.binary_closing(~np.isnan(g), iterations=3)
    dtm = fill_gaps(despike(fill_gaps(g), classified))
    ups, downs = horizon_angles(dtm)
    layers = {
        'dtm': dtm,
        'slrm': slrm(dtm),
        'svf': np.mean(1 - np.sin(np.clip(ups, 0, None)), axis=0),
        'openness_pos': np.mean(np.pi / 2 - ups, axis=0),
        'openness_neg': np.mean(np.pi / 2 + downs, axis=0),
        'hillshade_multi': np.mean([hillshade(dtm, a) for a in (315, 45, 135, 225, 0, 90)], axis=0),
    }
    save(f'{out}/coverage.tif', cov.astype('float32'), tf, crs)
    for k, v in layers.items():
        save(f'{out}/{k}.tif', v, tf, crs); to_png(f'{out}/{k}.png', v)
    # composite view archaeologists use: local relief in red, sky-view in green, openness in blue
    from PIL import Image
    def n(a):
        lo, hi = np.nanpercentile(a, [2, 98]); return np.clip((a - lo) / (hi - lo + 1e-9), 0, 1)
    rgb = np.dstack([n(layers['slrm']), n(layers['svf']), n(layers['openness_pos'])])
    Image.fromarray((rgb * 255).astype('uint8')).save(f'{out}/composite.png')
    meta = {'tiles': [os.path.basename(p) for p in paths], 'shape': dtm.shape, 'res_m': RES,
            'bounds': [tf.c, tf.f - dtm.shape[0] * RES, tf.c + dtm.shape[1] * RES, tf.f],
            'crs': crs.to_string() if crs else None, 'ground_classified': classified, 'ground_points': int(len(x))}
    json.dump(meta, open(f'{out}/meta.json', 'w'), indent=1); print(json.dumps(meta))

if __name__ == '__main__':
    main()
