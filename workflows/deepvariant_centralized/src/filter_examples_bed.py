#!/usr/bin/env python3
"""Keep only the DeepVariant examples whose position falls inside a BED.

Used to turn the +/-100 bp padded examples into the unpadded set without
remaking them. Pure Python (no TensorFlow): reads gzipped TFRecords, reads the
'locus' feature of each tf.train.Example, and copies the raw record (with its
original CRCs) to the output when the variant start lies in the BED.

  # look at one file first (feature names + a few loci)
  python3 filter_examples_bed.py --inspect FILE.tfrecord-00000-of-00001.gz

  # filter every *.tfrecord-*.gz in IN_DIR into OUT_DIR (same file names)
  python3 filter_examples_bed.py --bed unpadded.bed --in_dir IN --out_dir OUT --jobs 60

Re-running skips files that already have a .done marker in OUT_DIR.
Writes OUT_DIR/filter_summary.tsv (file, kept, total).
"""
import argparse, bisect, glob, gzip, io, os, struct, sys, time
from multiprocessing import get_context


# ---------------------------------------------------------------- protobuf
def _varint(buf, i):
    r = s = 0
    while True:
        b = buf[i]; i += 1
        r |= (b & 0x7F) << s
        if b < 0x80:
            return r, i
        s += 7


def _fields(buf, i, end):
    """Yield (field_number, wire_type, value_or_(start,end)) for buf[i:end]."""
    while i < end:
        key, i = _varint(buf, i)
        fn, wt = key >> 3, key & 7
        if wt == 0:
            v, i = _varint(buf, i); yield fn, wt, v
        elif wt == 2:
            n, i = _varint(buf, i); yield fn, wt, (i, i + n); i += n
        elif wt == 1:
            i += 8
        elif wt == 5:
            i += 4
        else:
            raise ValueError('unsupported wire type %d' % wt)


def features(rec):
    """Return {name: (kind, first_value)} for a serialized tf.train.Example.
    kind: 'bytes' (value bytes), 'float'/'int64' (raw slice length)."""
    out = {}
    for fn, wt, v in _fields(rec, 0, len(rec)):           # Example
        if fn != 1 or wt != 2: continue
        for fn2, wt2, (a, b) in _fields(rec, v[0], v[1]):  # Features.feature map entries
            if fn2 != 1: continue
            name, feat = None, None
            for fn3, wt3, v3 in _fields(rec, a, b):        # entry: key=1, value=2
                if fn3 == 1: name = bytes(rec[v3[0]:v3[1]]).decode()
                elif fn3 == 2: feat = v3
            if name is None or feat is None: continue
            kind, val = '?', None
            for fn4, wt4, v4 in _fields(rec, feat[0], feat[1]):   # Feature oneof
                kind = {1: 'bytes', 2: 'float', 3: 'int64'}.get(fn4, '?')
                if fn4 == 1:
                    for fn5, wt5, v5 in _fields(rec, v4[0], v4[1]):  # BytesList.value
                        val = bytes(rec[v5[0]:v5[1]]); break
                else:
                    val = v4[1] - v4[0]
            out[name] = (kind, val)
    return out


def locus(rec):
    """Fast path: return the 'locus' bytes (e.g. b'chr20:10001-10001') or None."""
    for fn, wt, v in _fields(rec, 0, len(rec)):
        if fn != 1 or wt != 2: continue
        for fn2, wt2, (a, b) in _fields(rec, v[0], v[1]):
            if fn2 != 1: continue
            # entry key is the first field; check it before touching the value
            k, j = _varint(rec, a)
            if k >> 3 != 1: continue
            n, j = _varint(rec, j)
            if bytes(rec[j:j + n]) != b'locus': continue
            for fn3, wt3, v3 in _fields(rec, a, b):
                if fn3 != 2: continue
                for fn4, wt4, v4 in _fields(rec, v3[0], v3[1]):
                    if fn4 != 1: continue
                    for fn5, wt5, v5 in _fields(rec, v4[0], v4[1]):
                        return bytes(rec[v5[0]:v5[1]])
    return None


def parse_locus(s):
    """b'chr20:10,001-10,002' -> ('chr20', 10000)  (0-based start)."""
    s = s.decode().replace(',', '')
    chrom, rng = s.rsplit(':', 1)
    return chrom, int(rng.split('-')[0]) - 1


# ---------------------------------------------------------------- TFRecord io
def records(path):
    """Yield (raw_bytes_including_crcs, data_memoryview) for each record."""
    with gzip.open(path, 'rb') as fh:
        f = io.BufferedReader(fh, 1 << 22)
        while True:
            head = f.read(12)
            if not head:
                return
            if len(head) < 12:
                raise IOError('truncated record header in %s' % path)
            n = struct.unpack('<Q', head[:8])[0]
            body = f.read(n + 4)
            if len(body) < n + 4:
                raise IOError('truncated record in %s' % path)
            yield head + body, memoryview(body)[:n]


# ---------------------------------------------------------------- BED
BED = {}


def load_bed(path):
    iv = {}
    with open(path) as f:
        for line in f:
            if not line.strip() or line.startswith(('#', 'track', 'browser')): continue
            c, s, e = line.split('\t')[:3]
            iv.setdefault(c, []).append((int(s), int(e)))
    bed = {}
    for c, lst in iv.items():
        lst.sort()
        merged = []
        for s, e in lst:
            if merged and s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        bed[c] = ([m[0] for m in merged], [m[1] for m in merged])
    return bed


def in_bed(chrom, pos0):
    t = BED.get(chrom)
    if t is None: return False
    k = bisect.bisect_right(t[0], pos0) - 1
    return k >= 0 and pos0 < t[1][k]


def _init(bed_path):
    global BED
    BED = load_bed(bed_path)


def filter_one(args):
    src, out_dir, level = args
    name = os.path.basename(src)
    dst = os.path.join(out_dir, name)
    done = dst + '.done'
    if os.path.exists(done):
        with open(done) as f:
            return f.read().strip()
    kept = total = 0
    tmp = dst + '.tmp'
    with gzip.open(tmp, 'wb', compresslevel=level) as out:
        for raw, data in records(src):
            total += 1
            loc = locus(data)
            if loc is None:
                raise ValueError('%s: record %d has no locus feature (run --inspect)' % (src, total))
            if in_bed(*parse_locus(loc)):
                out.write(raw); kept += 1
    os.replace(tmp, dst)
    line = '%s\t%d\t%d' % (name, kept, total)
    with open(done, 'w') as f:
        f.write(line + '\n')
    return line


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--inspect', metavar='FILE')
    ap.add_argument('--bed')
    ap.add_argument('--in_dir')
    ap.add_argument('--out_dir')
    ap.add_argument('--pattern', default='*.tfrecord-*.gz')
    ap.add_argument('--jobs', type=int, default=os.cpu_count())
    ap.add_argument('--level', type=int, default=3, help='gzip level of the output (1 fastest)')
    ap.add_argument('--limit', type=int, default=0, help='only the first N files (testing)')
    a = ap.parse_args()

    if a.inspect:
        for k, (raw, data) in enumerate(records(a.inspect)):
            if k == 0:
                for name, (kind, val) in sorted(features(data).items()):
                    show = val if kind == 'bytes' and val is not None and len(val) < 80 else \
                        ('<%d bytes>' % len(val) if kind == 'bytes' and val is not None else '<%s, %s B>' % (kind, val))
                    print('  %-28s %s' % (name, show))
            loc = locus(data)
            print('record %d locus=%s parsed=%s' % (k, loc, parse_locus(loc) if loc else None))
            if k >= 4: break
        return

    if not (a.bed and a.in_dir and a.out_dir):
        ap.error('--bed, --in_dir and --out_dir are required (or use --inspect)')
    os.makedirs(a.out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.in_dir, a.pattern)))
    if a.limit: files = files[:a.limit]
    if not files:
        sys.exit('no files match %s/%s' % (a.in_dir, a.pattern))
    print('%d files, %d jobs, bed %s' % (len(files), a.jobs, a.bed), flush=True)
    t0 = time.time(); K = T = 0
    summary = open(os.path.join(a.out_dir, 'filter_summary.tsv'), 'a')
    with get_context('fork').Pool(a.jobs, initializer=_init, initargs=(a.bed,)) as pool:
        for i, line in enumerate(pool.imap_unordered(filter_one, [(f, a.out_dir, a.level) for f in files]), 1):
            summary.write(line + '\n'); summary.flush()
            _, k, t = line.split('\t'); K += int(k); T += int(t)
            if i % 50 == 0 or i == len(files):
                print('%d/%d files  kept %d of %d (%.1f%%)  %.0f min' %
                      (i, len(files), K, T, 100.0 * K / max(T, 1), (time.time() - t0) / 60), flush=True)
    print('DONE kept %d of %d examples (%.1f%%)' % (K, T, 100.0 * K / max(T, 1)))


if __name__ == '__main__':
    main()
