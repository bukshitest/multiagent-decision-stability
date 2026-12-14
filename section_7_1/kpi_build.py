"""Build anonymized department x degree-group x criterion matrices from the KPI export."""
import sys, json
import numpy as np, pandas as pd

# Usage: kpi_build.py <raw_export.xlsx> <output_dir> <private_code_key.csv>
# The private key (columns: code, kafedra) assigns randomly permuted codes D01-D35 to department
# names. It is kept by the authors and is not distributed; without it the codes cannot be linked
# to departments.
src, outdir, keyfile = sys.argv[1], sys.argv[2], sys.argv[3]
d = pd.read_excel(src, header=None)
h0 = d.iloc[0]
b = d.iloc[3:].reset_index(drop=True)
b = b[b[1].notna()].reset_index(drop=True)
# drop exact duplicate teacher records (same normalized name, identical data)
_key = b[1].astype(str).str.lower().str.strip()
_dup = b.assign(_k=_key).drop(columns=[0, 1]).astype(str).duplicated()
print('dropped duplicate records:', int(_dup.sum()))
b = b[~_dup].reset_index(drop=True)
num = lambda s: pd.to_numeric(s.astype(str).str.replace(',', '.'), errors='coerce').fillna(0.0)

items = {c: h0[c] for c in range(6, 180) if isinstance(h0[c], str)}
col = {name: c + 1 for c, name in items.items()}  # 'Jami / Balli' column


def pick(*keys):
    out = []
    for k in keys:
        m = [n for n in col if n.startswith(k)]
        assert len(m) == 1, (k, m)
        out.append(m[0])
    return out


CRIT = {
    'research': pick('Web of science', 'Maqola Scopus', 'Scopus h-indeks', 'OAK jurnali', 'OAKda qayd',
                     'Konfrensiya materiallari', 'Patent', 'Monografiya', 'Dasturiy mahsulot',
                     'Hisobot yilida ilmiy daraja', 'Davlat grantlari', 'Xo‘jalik shartnoma'),
    'teaching': pick('O‘quv adabiyotlari', 'Talaba yutuqlari', 'Bitiruvchilar bandligini', 'Kuratorlik faoliyati'),
    'international': pick('Xorijiy OTMda dars', 'Chet tilida fan', 'Xorijiy til bilish', 'Xorijiy OTM magistratura',
                          'Xorijiy grantlar', 'QS World University'),
}
used = sum(CRIT.values(), [])
excluded = [n for n in col if n not in used]

T = pd.DataFrame({k: sum(num(b[col[n]]) for n in v) for k, v in CRIT.items()})
dsc, phd, prof, dots = (num(b[c]) for c in (52, 54, 56, 58))
grp = np.where((dsc > 0) | (prof > 0), 0, np.where((phd > 0) | (dots > 0), 1, 2))
key = pd.read_csv(keyfile, encoding='utf-8-sig')
code = dict(zip(key['kafedra'], key['code']))  # randomly permuted anonymous codes
assert set(b[4].unique()) <= set(code), 'department missing from the private key'
T['dept'] = b[4].map(code); T['group'] = grp; T['rate'] = pd.to_numeric(b[5], errors='coerce')

depts = sorted(T['dept'].unique())
n, K, m = len(depts), 3, 3
raw = np.full((K, n, m), np.nan); cnt = np.zeros((K, n), int)
for g in range(K):
    for x, dp in enumerate(depts):
        s = T[(T.group == g) & (T.dept == dp)]
        cnt[g, x] = len(s)
        if len(s):
            raw[g, x] = s[['research', 'teaching', 'international']].mean().values
filled = raw.copy()
for g in range(K):
    med = np.nanmedian(raw[g], axis=0)
    for x in range(n):
        if np.isnan(raw[g, x]).any():
            filled[g, x] = med
lo = filled.min(axis=(0, 1)); hi = filled.max(axis=(0, 1))
F0 = (filled - lo) / (hi - lo)

np.save(f'{outdir}/F0.npy', F0)
info = dict(teachers=int(len(T)), departments=n, faculties=int(b[3].nunique()),
            group_sizes=[int((grp == g).sum()) for g in range(K)],
            group_dept_coverage=[int((cnt[g] > 0).sum()) for g in range(K)],
            empty_cells=int((cnt == 0).sum()), small_cells_le2=int(((cnt > 0) & (cnt <= 2)).sum()),
            rate_counts={str(k): int(v) for k, v in T['rate'].value_counts().items()},
            raw_min=lo.round(3).tolist(), raw_max=hi.round(3).tolist(),
            criteria={k: v for k, v in CRIT.items()}, excluded=excluded)
# Department sizes are not released: with public staff lists they could identify departments.
json.dump(info, open(f'{outdir}/data_summary.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in info.items() if k != 'criteria'}, ensure_ascii=False, indent=1))
