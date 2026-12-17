"""Regression gate for the external 16-fixture ribbon and 72-frame motion probes.

Run against fresh headless probe logs from the same native build. The fixture
assets are external to this repository, so this check consumes probe output.
"""
import argparse
from ast import literal_eval
from statistics import median
import re
from pathlib import Path


RIBBONS = {f'ex{i:02d}' for i in range(1, 13)}
CONTROLS = {'legacy_ex04', 'legacy_ex07', 'legacy_ex08', 'blue_hair'}
STYLES = {'ANIME', 'REALISTIC'}


def load(path):
    data = path.read_bytes()
    return data.decode('utf-16' if data.startswith(b'\xff\xfe') else 'utf-8', errors='replace')


def fields(line):
    return {k: float(v) for k, v in re.findall(r'(\w+)=([-+\d.eE]+)', line) if re.fullmatch(r'[-+\d.eE]+', v) and any(c.isdigit() for c in v)}


def verify_geometry(log):
    cases = {}
    for section in log.split('INPUT ')[1:]:
        lines = section.splitlines()
        fixture, style = lines[0].split()
        key = fixture, style
        assert key not in cases, f'duplicate geometry case {key}'
        result = next((x for x in lines if x.startswith('RESULT ')), None)
        assert result, f'missing geometry result {key}'
        assert not any(x.startswith('ERROR ') for x in lines), key
        accepted = next((x for x in lines if x.startswith('RIBBON_ACCEPT ')), None)
        if fixture in RIBBONS:
            assert accepted, f'{key} rejected ribbon'
            fit = fields(accepted)
            polish = fields(next(x for x in lines if x.startswith('RIBBON_POLISH ')))
            hems = fields(next(x for x in lines if x.startswith('RIBBON_HEMS ')))
            assert fit['transverse_locks'] == 0, key
            assert polish['max_curtain_width_R'] <= .3201, key
            assert fields(result)['blunt'] == 0, key
            assert hems['stubs_after'] <= hems['stubs_before'], key
            assert fields(result)['true_crown'] >= .94, key
            if fixture == 'ex07':
                assert polish['flyaways'] >= 1, key
            if fixture in ('ex09', 'ex12'):
                assert hems['detached_pruned'] >= 1, key
        else:
            assert accepted is None and any(x.startswith('RIBBON_REJECT ') for x in lines), key
        cases[key] = result
    assert set(cases) == {(f, s) for f in RIBBONS | CONTROLS for s in STYLES}
    print('Geometry regression: 32/32 configurations passed')


def verify_continuity(log):
    """Measure emitted guide geometry in the canonical head frame, in R units."""
    checked = set()
    for section in log.split('INPUT ')[1:]:
        lines = section.splitlines()
        fixture, style = lines[0].split()
        if fixture not in {'ex01', 'ex07', 'ex12'}:
            continue
        key = fixture, style
        crown = fields(next(line for line in lines if line.startswith('CROWN_DENSE ')))
        result = next(line for line in lines if line.startswith('RESULT '))
        assert fields(result)['true_crown'] == 1, key
        assert crown['total'] >= 950, key
        if fixture in {'ex07', 'ex12'} and style == 'ANIME':
            assert crown['holes'] == 0, key
        elif fixture in {'ex07', 'ex12'}:
            assert crown['holes'] <= 2, key

        guides = []
        for line in lines:
            if not line.startswith('LOCK '):
                continue
            root, crest, tip = map(literal_eval, re.findall(r'\[[^\]]+\]', line))
            _, lock_id, kind, length, *_ = line.split()
            forward, crest_index, max_step = line.split()[-3:]
            guides.append((int(lock_id), int(kind), float(length), root, crest, tip,
                           float(forward), int(crest_index), float(max_step)))
        assert len(guides) == int(result.split()[4]), key
        lengths = []
        shingles = []
        crest_shards = []
        arched = [[], []]
        for lock_id, kind, length, root, crest, tip, forward, crest_index, max_step in guides:
            ahoge = tip[2] > 1.05 and tip[2] > root[2] + .10 and root[2] > .47
            if forward > .35 and tip[2] > -.8 and not ahoge:
                lengths.append(length)
                if tip[2] > .35 and length < 1.45:
                    shingles.append(lock_id)
            if length < .70 and min(root[2], tip[2]) > .85 and not ahoge:
                crest_shards.append(lock_id)
            if (kind == 1 and root[2] > .72 and abs(root[1]) > .50 and
                    crest[2] - root[2] > .085 and crest[2] - tip[2] > .74 and
                    abs(crest[1]) - abs(root[1]) > .17 and crest_index > 0 and length > 1.35):
                assert max_step < .20, (key, lock_id, max_step)
                arched[root[1] > 0].append(lock_id)
        if fixture in {'ex07', 'ex12'}:
            assert not shingles, (key, shingles)
            minimum = 1.10 if fixture == 'ex07' else 1.50
            assert median(lengths) >= minimum, (key, median(lengths))
            print(f'{fixture} {style} fringe {len(lengths)} guides, median {median(lengths):.3f}R, '
                  f'{len(shingles)} shingles, {int(crown["holes"])} dense crown misses')
        else:
            assert not crest_shards, (key, crest_shards)
            assert min(map(len, arched)) >= 2, (key, arched)
            print(f'{fixture} {style} continuous bundled arches {list(map(len, arched))}, '
                  f'{len(crest_shards)} short crest shards')
        checked.add(key)
    assert checked == {(f, s) for f in {'ex01', 'ex07', 'ex12'} for s in STYLES}


def verify_emitted_fringe(log):
    """Check rendered row widths and frontal ray coverage, including crown gaps."""
    failures = []
    checked = set()
    for section in log.split('INPUT ')[1:]:
        lines = section.splitlines()
        fixture, style = lines[0].split()
        if fixture not in RIBBONS or style != 'ANIME':
            continue
        checked.add(fixture)
        rows = [fields(line) for line in lines if line.startswith('FRINGE_ROW ')]
        assert rows, f'{fixture}: missing emitted-row measurements'
        penultimate = [row['pen'] for row in rows]
        maximum = max(penultimate)
        middle = median(penultimate)
        third = max(row['third'] for row in rows)
        if maximum > .35 or middle > .25 or third > .6001:
            failures.append(f'{fixture}: taper max={maximum:.5f}, median={middle:.5f}, third={third:.5f}')
        if fixture not in {'ex01', 'ex07', 'ex12'}:
            continue
        scraps = [int(row['id']) for row in rows if row['length'] < .55 or row['width'] < .055]
        mid_roots = [int(row['id']) for row in rows if row['root_z'] < .78]
        shingles = [int(row['id']) for row in rows if 0 <= row['tip_z'] <= .35 and
                    (row['pen'] > .35 or row['root_z'] < .78)]
        crown = fields(next(line for line in lines if line.startswith('CROWN_DENSE ')))
        front = fields(next(line for line in lines if line.startswith('FRONT_DENSE ')))
        assert crown['total'] >= 950 and front['total'] >= 1000, fixture
        if scraps or mid_roots or shingles:
            failures.append(f'{fixture}: scraps={scraps}, mid-roots={mid_roots}, shingles={shingles}')
        if crown['holes'] or front['holes']:
            failures.append(f'{fixture}: crown misses={int(crown["holes"])}/{int(crown["total"])}, '
                            f'front misses={int(front["holes"])}/{int(front["total"])}')
        if fixture == 'ex01':
            arches = [0, 0]
            hooks = []
            for line in lines:
                if not line.startswith('LOCK '):
                    continue
                root, crest, tip = map(literal_eval, re.findall(r'\[[^\]]+\]', line))
                _, lock_id, kind, length, *_ = line.split()
                max_step = float(line.split()[-1])
                outer_crest = crest[2] > 1.20 and abs(crest[1]) > .90 and abs(tip[1]) > 1.10
                if not outer_crest:
                    continue
                if (int(kind) != 1 or tip[2] > .55 or root[2] > 1.22 or
                        not .50 < abs(root[1]) < .90 or max_step >= .20):
                    hooks.append(int(lock_id))
                else:
                    arches[root[1] > 0] += 1
            if hooks or min(arches) < 1:
                failures.append(f'{fixture}: disconnected crest sections={hooks}, tie-to-tip arches={arches}')
        print(f'{fixture}: {len(rows)} front cards, taper max={maximum:.3f}, median={middle:.3f}, '
              f'{len(scraps)} scraps, {len(mid_roots)} mid-roots, {len(shingles)} shingles, '
              f'{int(front["holes"])} frontal and {int(crown["holes"])} crown misses')
    assert checked == RIBBONS, checked
    assert not failures, '\n'.join(failures)
    print('Emitted fringe regression: all 12 ANIME configurations passed')


def verify_motion(logs):
    cases = {}
    for log in logs:
        for line in log.splitlines():
            if not line.startswith('SWEEP '):
                continue
            _, fixture, style, *_ = line.split()
            key = fixture, style
            assert key not in cases, key
            m = fields(line)
            assert m['sb'] == 1 and m['flips'] == 0 and m['invs'] == 0, key
            assert m['strain'] <= .35 and m['root'] < 1e-6 and m['settle'] < .02, key
            assert m['reversals'] < .15 and m['jerk'] < .006, key
            if fixture == 'ex08':
                assert m['ropes'] == 2, key
            cases[key] = m
    assert set(cases) == {(f, s) for f in RIBBONS for s in STYLES}
    print('Motion regression: 24/24 configurations passed')


def verify_hanging_gaps(log):
    # The optional rendered-mesh probe measures each sampled low card against
    # the BVH of all other cards, with distances normalized by skull radius.
    cases = set()
    for section in log.split('INPUT ')[1:]:
        lines = section.splitlines()
        fixture, style = lines[0].split()
        assert not any(line.startswith('ERROR ') for line in lines), fixture
        assert any(line.startswith('RESULT ') for line in lines), fixture
        for line in lines:
            if line.startswith('LOW '):
                gap = float(re.search(r' gap ([\d.]+)', line)[1])
                assert gap < .05, f'{fixture} {style}: {line}'
        cases.add((fixture, style))
    assert {('ex09', 'ANIME'), ('ex12', 'ANIME')} <= cases
    print('Hanging-fragment gap regression passed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--geometry-log', required=True, type=Path)
    parser.add_argument('--physics-logs', required=True, nargs='+', type=Path)
    parser.add_argument('--gap-log', type=Path)
    args = parser.parse_args()
    geometry = load(args.geometry_log)
    # Run each independent gate even if a geometric acceptance criterion fails.
    failures = []
    for check in (lambda: verify_geometry(geometry),
                  lambda: verify_continuity(geometry),
                  lambda: verify_emitted_fringe(geometry),
                  lambda: verify_motion(load(path) for path in args.physics_logs)):
        try:
            check()
        except AssertionError as exc:
            failures.append(str(exc))
    if failures:
        raise AssertionError('\n'.join(failures))

    if args.gap_log:
        verify_hanging_gaps(load(args.gap_log))
