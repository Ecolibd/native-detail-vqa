"""Recompute the main tables and Figure 3 data from paired model outcomes."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent


def decode(block, n):
    out = {}
    for name, bits in block.items():
        if len(bits) != n or set(bits) - set("01"):
            raise ValueError(f"Invalid binary column: {name}")
        out[name] = np.fromiter(map(int, bits), dtype=np.int64)
    return out


def interval_factory(groups):
    clusters = np.asarray(groups, dtype=int)
    sizes = np.bincount(clusters)
    assert np.all(sizes > 0)
    draws = np.random.default_rng(20261207).integers(0, len(sizes), (10000, len(sizes)))
    den = sizes[draws].sum(axis=1)

    def interval(d, adjusted=False):
        sums = np.bincount(clusters, weights=d)
        diffs = sums[draws].sum(axis=1) / den
        alpha = 0.0125 if adjusted else 0.025
        return [round(float(x * 100), 5) for x in
                [np.mean(d), *np.quantile(diffs, [alpha, 1 - alpha])]]
    return interval


def run(data):
    output = {}
    decomposition = {}
    for ds, n, ng in [('vstar', 191, 191), ('zoom', 844, 800)]:
        dataset = data[ds]
        g = dataset['cluster']
        assert len(g) == n and len(set(g)) == ng
        ci = interval_factory(g)
        summary = output[ds] = {}
        for model, block in dataset['bench'].items():
            b = decode(block, n)
            delta = b['evidence:N'] - b['evidence:P448']
            summary['T1_' + model] = dict(native=int(b['evidence:N'].sum()),
                                            preview=int(b['evidence:P448'].sum()),
                                            gain=ci(delta), corrections=int((delta > 0).sum()),
                                            regressions=int((delta < 0).sum()))
            if model == 'Q3':
                center = b['center:N'] - b['center:P448']
                summary['T2'] = dict(tight=ci(delta), center=ci(center),
                                     context=ci(b['context:N'] - b['context:P448']),
                                     tight_minus_center=ci(delta - center))
                summary['dose'] = {edge: ci(b['evidence:N'] - b['evidence:P' + edge])
                                   for edge in ('224', '448', '896')}
        full = decode(dataset['global'], n)
        summary['T3'] = {k: ci(full['N'] - full[k]) for k in ('G672', 'G896')}
        shift = decode(dataset['shift'], n)
        summary['translation'] = {
            suffix or 'aligned': {'N-P': ci(shift['N'+suffix] - shift['P'+suffix]),
                                  'N-G896': ci(shift['N'+suffix] - shift['G'])}
            for suffix in ('', '50', '20')}
        if ds != 'vstar':
            continue
        valid = decode({'v': dataset['valid']}, n)['v'].astype(bool)
        assert valid.sum() == 122
        for model in ['Q3', 'S2']:
            a = decode(dataset['factorial'][model], n)
            aligned = a['A896'] - a['A224']
            shifted = a['B896'] - a['B224']
            summary['T4_'+model] = dict(patch=ci(a['focus'] - a['offset'], model=='Q3'),
                                        interaction=ci(aligned - shifted, model=='Q3'),
                                        aligned=ci(aligned), shifted=ci(shifted))
            b = decode(dataset['automatic'][model], n)
            assert not (b['predN'][~valid].any() or b['predP'][~valid].any())
            pred = b['predN'] - b['predP']
            ref = b['refN'] - b['refP']
            diff = pred - ref
            for k in ['N', 'P']:
                b['fallback'+k] = np.where(valid, b['pred'+k], b['G896'])
            assert np.array_equal(b['fallbackN'] - b['fallbackP'], pred)
            summary['T5_'+model] = dict(counts={k: int(v.sum()) for k,v in b.items()},
                predicted=ci(pred, model=='Q3'), reference=ci(ref),
                strict_vs_full=ci(b['predN'] - b['G896'], model=='Q3'),
                fallback_vs_full=ci(b['fallbackN'] - b['G896']), change=ci(diff))
            by_group = decomposition[{'Q3':'qwen','S2':'smol'}[model]] = {}
            for name, mask in [('all', np.ones(n, bool)), ('missing', ~valid), ('valid', valid)]:
                by_group[name] = dict(n=int(mask.sum()), ref=int(ref[mask].sum()),
                    pred=int(pred[mask].sum()), difference=int(diff[mask].sum()),
                    contribution=ci(mask * diff))
    return output, decomposition


if __name__ == '__main__':
    results, groups = run(json.loads((ROOT / 'scores.json').read_text(encoding='utf8')))
    for file, payload in [('results.json', results), ('decomposition.json', groups)]:
        (ROOT / file).write_text(json.dumps(payload, indent=2) + '\n', encoding='utf8')
    for model in ['Q3', 'S2']:
        print(model, results['vstar']['T5_' + model])

