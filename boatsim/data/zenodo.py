"""Zenodo client for the Seatizen records (data plan §4).

- Every API answer is cached on disk (zenodo.cache_dir/api), so a rerun makes no API calls.
- Requests wait zenodo.min_interval_s between each other and retry with back-off: Zenodo once
  answered 403 "unusual traffic" while testing, and refuses requests without a User-Agent.
- RemoteFile is a seekable file over HTTP range requests, so zipfile can read a remote zip's
  directory without fetching the zip.
- fetch_member() fetches one member of a remote zip, whole, and resumes an interrupted fetch.
"""

import io
import json
import pathlib
import struct
import time
import zipfile
import zlib

import requests

_MiB = 2 ** 20


class ZenodoError(RuntimeError):
  pass


class Zenodo:

  def __init__(self, zcfg, log=print):
    """zcfg: the datasets.seatizen.zenodo block of data.yaml."""
    self.cfg = zcfg
    self.api_url = zcfg.api.rstrip('/')
    self.cache = pathlib.Path(zcfg.cache_dir)
    (self.cache / 'api').mkdir(parents=True, exist_ok=True)
    self.session = requests.Session()
    self.session.headers['User-Agent'] = zcfg.user_agent
    self.log = log
    self._last = 0.0

  # --- raw HTTP ------------------------------------------------------------

  def _wait(self):
    wait = self.cfg.min_interval_s - (time.time() - self._last)
    if wait > 0:
      time.sleep(wait)
    self._last = time.time()

  def get(self, url, byte_range=None, stream=False):
    """GET with rate limit and retries. byte_range: (first, last), inclusive."""
    headers = {}
    if byte_range:
      headers['Range'] = 'bytes=%d-%d' % tuple(byte_range)
    wait = self.cfg.backoff_s
    for attempt in range(self.cfg.retries + 1):
      self._wait()
      try:
        r = self.session.get(url, headers=headers, stream=stream,
                             timeout=self.cfg.timeout_s)
        if r.status_code == 404:
          raise ZenodoError(f'404 {url}')
        if r.status_code in (200, 206):
          if byte_range and r.status_code != 206:
            raise ZenodoError(f'range request answered {r.status_code}: {url}')
          return r
        err = f'HTTP {r.status_code}'
      except requests.RequestException as e:
        err = str(e)
      if attempt == self.cfg.retries:
        raise ZenodoError(f'{err} after {attempt + 1} tries: {url}')
      self.log(f'  zenodo: {err}; retry in {wait:.0f} s')
      time.sleep(wait)
      wait *= 2
    raise AssertionError('unreachable')

  def api(self, path, cache_name):
    """JSON from {api}/{path}, cached as api/{cache_name}.json."""
    cache = self.cache / 'api' / f'{cache_name}.json'
    if cache.exists():
      return json.loads(cache.read_text())
    data = self.get(f'{self.api_url}/{path}').json()
    tmp = cache.with_suffix('.tmp')
    tmp.write_text(json.dumps(data))
    tmp.replace(cache)
    return data

  # --- records ---------------------------------------------------------------

  def versions(self, doi_or_id):
    """Every version of a record, newest first: list of
    {id, created, version, files: {name: {size, url}}}.

    Accepts the concept DOI the Atlas index gives (https://doi.org/10.5281/zenodo.N) or an id.
    /versions needs a record id, so the concept is resolved first.
    """
    rid = str(doi_or_id).rsplit('.', 1)[-1].rsplit('/', 1)[-1]
    rec = self.api(rid, f'rec_{rid}')
    lid = rec['id']
    hits, page = [], 1
    while True:
      ans = self.api(f'{lid}/versions?size=25&page={page}&allversions=true',
                     f'vers_{lid}_p{page}')
      hits += ans['hits']['hits']
      if len(hits) >= ans['hits']['total'] or not ans['hits']['hits']:
        break
      page += 1
    out = []
    for h in sorted(hits, key=lambda h: h['created'], reverse=True):
      files = {f['key']: dict(size=f['size'], url=f['links']['self'])
               for f in h.get('files', [])}
      out.append(dict(id=h['id'], created=h['created'][:10],
                      version=h['metadata'].get('version') or '', files=files))
    return out

  def fetch_file(self, url, out, size=None):
    """Download a whole (small) file to out, unless it is already there."""
    out = pathlib.Path(out)
    if out.exists() and (size is None or out.stat().st_size == size):
      return out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + '.part')
    r = self.get(url, stream=True)
    with open(tmp, 'wb') as f:
      for chunk in r.iter_content(_MiB):
        f.write(chunk)
    if size is not None and tmp.stat().st_size != size:
      raise ZenodoError(f'{url}: got {tmp.stat().st_size} bytes, expected {size}')
    tmp.replace(out)
    return out

  # --- remote zips -------------------------------------------------------------

  def zip_members(self, url, size):
    """{name: ZipInfo} of a remote zip, from its directory only (a few range requests)."""
    with zipfile.ZipFile(RemoteFile(self, url, size)) as z:
      return {i.filename: i for i in z.infolist()}

  def member_data_offset(self, url, info):
    """Byte offset where a member's (compressed) data starts in the remote zip."""
    head = self.get(url, (info.header_offset, info.header_offset + 29)).content
    if head[:4] != b'PK\x03\x04':
      raise ZenodoError(f'no local header at {info.header_offset} in {url}')
    n, e = struct.unpack('<HH', head[26:30])
    return info.header_offset + 30 + n + e

  def fetch_member_head(self, url, info, nbytes):
    """The first nbytes of a member's compressed data, inflated (for headers and overviews)."""
    start = self.member_data_offset(url, info)
    nbytes = min(info.compress_size, int(nbytes))
    raw = self.get(url, (start, start + nbytes - 1)).content
    if info.compress_type == zipfile.ZIP_DEFLATED:
      return zlib.decompressobj(-15).decompress(raw)
    if info.compress_type == zipfile.ZIP_STORED:
      return raw
    raise ZenodoError(f'unsupported zip compression {info.compress_type}')

  def fetch_member(self, url, info, out, chunk_mb, progress_s=60):
    """Fetch one member of a remote zip, whole, to out.

    The compressed bytes go to out.zpart first (resumed with a range request if the
    fetch stopped), then are inflated to out and checked against the zip's CRC.
    """
    out = pathlib.Path(out)
    if out.exists() and out.stat().st_size == info.file_size:
      return out
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(out.suffix + '.zpart')
    start = self.member_data_offset(url, info)
    have = part.stat().st_size if part.exists() else 0
    if have > info.compress_size:
      part.unlink()
      have = 0
    t0, last, got0 = time.time(), time.time(), have
    stalls = 0
    while have < info.compress_size:
      before = have
      r = self.get(url, (start + have, start + info.compress_size - 1), stream=True)
      try:
        with open(part, 'ab') as f:
          for chunk in r.iter_content(chunk_mb * _MiB):
            f.write(chunk)
            have += len(chunk)
            if time.time() - last > progress_s:
              rate = (have - got0) / max(1e-9, time.time() - t0) / _MiB
              left = (info.compress_size - have) / max(rate * _MiB, 1)
              self.log(f'  {out.name}: {have / _MiB:,.0f} / '
                       f'{info.compress_size / _MiB:,.0f} MiB, {rate:.1f} MiB/s, '
                       f'~{left / 60:.0f} min left')
              last = time.time()
      except requests.RequestException as e:
        have = part.stat().st_size
        stalls = 0 if have > before else stalls + 1
        if stalls > self.cfg.retries:
          raise ZenodoError(f'{out.name}: no progress after {stalls} resumes')
        self.log(f'  fetch interrupted at {have / _MiB:,.0f} MiB ({e}); resuming')
        time.sleep(self.cfg.backoff_s)
    self._inflate(part, out, info)
    part.unlink()
    return out

  @staticmethod
  def _inflate(part, out, info):
    tmp = out.with_suffix(out.suffix + '.tmp')
    crc, n = 0, 0
    dec = (zlib.decompressobj(-15) if info.compress_type == zipfile.ZIP_DEFLATED
           else None)
    if info.compress_type not in (zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED):
      raise ZenodoError(f'unsupported zip compression {info.compress_type}')
    with open(part, 'rb') as src, open(tmp, 'wb') as dst:
      while True:
        raw = src.read(16 * _MiB)
        if not raw:
          break
        data = dec.decompress(raw) if dec else raw
        crc = zlib.crc32(data, crc)
        n += len(data)
        dst.write(data)
      if dec:
        data = dec.flush()
        crc = zlib.crc32(data, crc)
        n += len(data)
        dst.write(data)
    if n != info.file_size or (crc & 0xffffffff) != info.CRC:
      tmp.unlink()
      part.unlink()
      raise ZenodoError(f'{out.name}: inflated {n} bytes, CRC mismatch or wrong '
                        'size; the partial fetch was deleted, run again')
    tmp.replace(out)


class RemoteFile(io.RawIOBase):
  """Read-only seekable file over HTTP range requests, with a small read-ahead."""

  def __init__(self, client, url, size, readahead=_MiB):
    self.client, self.url, self.size = client, url, size
    self.pos = 0
    self.readahead = readahead
    self._buf_start, self._buf = 0, b''

  def seekable(self):
    return True

  def readable(self):
    return True

  def tell(self):
    return self.pos

  def seek(self, offset, whence=0):
    self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
    return self.pos

  def read(self, n=-1):
    if n is None or n < 0:
      n = self.size - self.pos
    n = min(n, self.size - self.pos)
    if n <= 0:
      return b''
    end = self.pos + n
    if not (self._buf_start <= self.pos and end <= self._buf_start + len(self._buf)):
      fetch_end = min(self.size, max(end, self.pos + self.readahead))
      self._buf = self.client.get(self.url, (self.pos, fetch_end - 1)).content
      self._buf_start = self.pos
    i = self.pos - self._buf_start
    data = self._buf[i:i + n]
    self.pos += len(data)
    return data

  def readinto(self, b):
    data = self.read(len(b))
    b[:len(data)] = data
    return len(data)
