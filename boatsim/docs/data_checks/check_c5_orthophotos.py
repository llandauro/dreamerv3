"""C5: does every drone flight have an orthophoto on Zenodo?

For each UAV session at the five sites: list all Zenodo versions of its record, find those holding
PROCESSED_DATA_PHOTOGRAMMETRY.zip, read the zip directory by range request, locate the
odm_orthophoto.tif member, fetch only the start of that member (GeoTIFF header + smallest
overviews), and record CRS, resolution, size and a coarse alpha outline.

Usage: python c5_fetch.py session_doi.csv OUT_DIR
"""
import sys, os, io, json, time, struct, zlib, zipfile, urllib.request, urllib.error
import numpy as np, pandas as pd

UA = 'boatsim-data/0.1'
MIN_INTERVAL = 1.0
SITES = ['REU-ST-LEU', 'REU-ST-LEU-PORT', 'REU-TROU-DEAU', 'REU-HERMITAGE', 'REU-TESSIER', 'REU-LA-SALINE']
_last = [0.0]


def get(url, rng=None, tries=6):
    for k in range(tries):
        wait = MIN_INTERVAL - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        h = {'User-Agent': UA}
        if rng:
            h['Range'] = 'bytes=%d-%d' % rng
        try:
            _last[0] = time.time()
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120) as r:
                return r.read(), r.headers
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            code = getattr(e, 'code', None)
            if code == 404:
                raise
            print('   retry', k, code, e, flush=True)
            time.sleep(15 * 2 ** k)
    raise RuntimeError('failed ' + url)


def api(url, cache):
    if os.path.exists(cache):
        return json.load(open(cache))
    d = json.loads(get(url)[0])
    json.dump(d, open(cache, 'w'))
    return d


class HttpFile(io.RawIOBase):
    def __init__(s, url, size):
        s.url, s.size, s.pos = url, size, 0
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.pos
    def seek(s, o, w=0):
        s.pos = {0: o, 1: s.pos + o, 2: s.size + o}[w]; return s.pos
    def read(s, n=-1):
        if n < 0: n = s.size - s.pos
        if n == 0: return b''
        d = get(s.url, (s.pos, s.pos + n - 1))[0]; s.pos += len(d); return d


def ortho_head(url, size, out_tif, first_mb):
    """Fetch the start of odm_orthophoto.tif inside the remote zip; write it inflated to out_tif."""
    f = HttpFile(url, size)
    z = zipfile.ZipFile(f)
    members = [i for i in z.infolist() if i.filename.endswith('.tif') or i.filename.endswith('.tiff')]
    info = {'tif_members': [(i.filename, i.file_size, i.compress_size) for i in members]}
    m = [i for i in members if i.filename.endswith('odm_orthophoto/odm_orthophoto.tif')]
    if not m:
        return info
    i = m[0]
    f.seek(i.header_offset); h = f.read(30); n, e = struct.unpack('<HH', h[26:30])
    start = i.header_offset + 30 + n + e
    nbytes = min(i.compress_size, int(first_mb * 2**20))
    raw = get(url, (start, start + nbytes - 1))[0]
    data = zlib.decompressobj(-15).decompress(raw) if i.compress_type == 8 else raw
    open(out_tif, 'wb').write(data)
    info.update(member=i.filename, file_size=i.file_size, compress_size=i.compress_size,
                method=i.compress_type, fetched_compressed=nbytes, inflated=len(data))
    return info


def read_head(path):
    import rasterio
    out = {}
    with rasterio.open(path) as ds:
        out.update(crs=str(ds.crs), width=ds.width, height=ds.height, count=ds.count,
                   res=list(ds.res), bounds=list(ds.bounds), overviews=ds.overviews(1),
                   dtype=ds.dtypes[0], tiled=ds.profile.get('tiled'),
                   compress=ds.profile.get('compress'),
                   layout=ds.tags(ns='IMAGE_STRUCTURE').get('LAYOUT'))
    # smallest overview that reads completely -> alpha outline
    for lvl in range(len(out['overviews']) - 1, -1, -1):
        try:
            with rasterio.open(path, overview_level=lvl) as ov:
                a = ov.read(ov.count)
                out['outline'] = dict(level=lvl, factor=out['overviews'][lvl], shape=list(a.shape),
                                      transform=list(ov.transform)[:6])
                return out, a
        except Exception as ex:
            out.setdefault('overview_errors', []).append(f'{lvl}: {str(ex)[:120]}')
    return out, None


def main(index_csv, outdir):
    os.makedirs(outdir + '/api', exist_ok=True); os.makedirs(outdir + '/head', exist_ok=True)
    d = pd.read_csv(index_csv)
    u = d[d.session_name.str.contains('_UAV')].copy()
    u['site'] = u.session_name.str.split('_').str[1]
    u = u[u.site.isin(SITES)].sort_values('session_name')
    res_path = outdir + '/c5_results.json'
    results = json.load(open(res_path)) if os.path.exists(res_path) else {}
    for _, r in u.iterrows():
        name = r.session_name
        if name in results and results[name].get('done'):
            continue
        print(name, flush=True)
        rid = r.session_doi.rsplit('.', 1)[1]
        rec = api(f'https://zenodo.org/api/records/{rid}', f'{outdir}/api/rec_{rid}.json')
        lid = rec['id']  # the index gives the concept DOI; /versions needs a record id
        hits, page = [], 1
        while True:
            vers = api(f'https://zenodo.org/api/records/{lid}/versions?size=25&page={page}&allversions=true',
                       f'{outdir}/api/vers_{lid}_p{page}.json')
            hits += vers['hits']['hits']
            if len(hits) >= vers['hits']['total'] or not vers['hits']['hits']:
                break
            page += 1
        hits = sorted(hits, key=lambda h: h['created'], reverse=True)
        res = dict(site=r.site, doi=r.session_doi, versions=[])
        for h in hits:
            files = {f['key']: f for f in h.get('files', [])}
            res['versions'].append(dict(id=h['id'], created=h['created'][:10],
                                        version=h['metadata'].get('version'),
                                        files={k: f['size'] for k, f in files.items()}))
        with_ph = [v for v in res['versions'] if 'PROCESSED_DATA_PHOTOGRAMMETRY.zip' in v['files']]
        res['n_versions'] = len(hits); res['photogrammetry_versions'] = [v['id'] for v in with_ph]
        if with_ph:
            v = with_ph[0]  # newest version holding the zip
            h = [h for h in hits if h['id'] == v['id']][0]
            f = [f for f in h['files'] if f['key'] == 'PROCESSED_DATA_PHOTOGRAMMETRY.zip'][0]
            url = f['links']['self']
            tif = f'{outdir}/head/{name}.tif'
            for mb in (6, 24, 64):
                try:
                    res['zip'] = ortho_head(url, f['size'], tif, mb)
                    if 'member' not in res['zip']:
                        break
                    hd, alpha = read_head(tif)
                    res['ortho'] = hd
                    if alpha is not None:
                        np.save(f'{outdir}/head/{name}_alpha.npy', alpha)
                        break
                except Exception as ex:
                    res['error'] = f'{mb} MB: {ex}'
                    print('   ', res['error'], flush=True)
            # keep only the header-sized part on disk
        res['done'] = True
        results[name] = res
        json.dump(results, open(res_path, 'w'), indent=1)
        o = res.get('ortho', {})
        print('   versions', res['n_versions'], 'with zip', len(with_ph), 'member', res.get('zip', {}).get('member'),
              o.get('crs'), o.get('res'), o.get('width'), o.get('height'), o.get('outline', {}).get('factor'), flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
