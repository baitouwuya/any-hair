import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { crc32, inflateSync } from 'node:zlib';
import { encodeCardsAtlasPng, exportCardsAtlasPng, exportCardsGlb } from '../src/cardsGltfExport.ts';
import { cardTriangleRanges, refitCardsMotionToMacroGuides } from '../src/cardsMotion.ts';
import { Matrix4, Quaternion, Texture, Vector3 } from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { formatAppError, getLang, setLang, SUPPORTED_LANGS, t as i18nT } from '../src/i18n.ts';
import { loadMeshFromArrayBuffer, prepareColliders, prepareMeshForSolver, rotateMeshUpAxis, selectMeshPart } from '../src/meshLoader.ts';
import { exportGroomAlembic, OgawaWriter } from '../src/alembicExport.ts';

const encode = (text) => new TextEncoder().encode(text).buffer;
const obj = encode(`v 0 0 0
v 1 0 0
v 0 1 0
vt 0 0.25
vt 1 0.5
vt 0 0.75
f 1/1 2/2 3/3`);

test('OBJ defaults to Z-up and retains bottom-origin UVs', async () => {
  const mesh = await loadMeshFromArrayBuffer(obj, 'hair.obj');
  assert.deepEqual([...mesh.vertexUv], [0, 0.25, 1, 0.5, 0, 0.75]);
  assert.deepEqual(mesh.triangleUv, mesh.vertexUv);
  assert.equal(mesh.positions[7], 1);
});

test('Y-up OBJ rotates to Z-up without flipping V, including the UI rotation', async () => {
  const mesh = await loadMeshFromArrayBuffer(obj, 'hair.obj', true, 'y');
  const rotated = rotateMeshUpAxis(await loadMeshFromArrayBuffer(obj, 'hair.obj'));
  for (const m of [mesh, rotated]) {
    assert.equal(m.positions[8], 1);
    assert.equal(m.normals[7], -1);
    assert.equal(m.vertexUv[1], 0.25);
    assert.equal(m.triangleUv[5], 0.75);
  }
});

// An oblique triangle makes inverse-transpose and ordinary vector transforms differ.
function gltf(scale) {
  const n = 1 / Math.sqrt(3);
  const bytes = Buffer.from(new Float32Array([
    0, 0, 0, 1, 0, 1, 0, 1, 1,
    -n, -n, n, -n, -n, n, -n, -n, n,
    0, 0.25, 1, 0.5, 0, 0.75,
  ]).buffer);
  return encode(JSON.stringify({
    asset: { version: '2.0' }, scenes: [{ nodes: [0] }], nodes: [{ mesh: 0, scale }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 } }] }],
    buffers: [{ byteLength: bytes.length, uri: `data:application/octet-stream;base64,${bytes.toString('base64')}` }],
    bufferViews: [{ buffer: 0, byteLength: bytes.length }],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [0, 0, 0], max: [1, 1, 1] },
      { bufferView: 0, byteOffset: 36, componentType: 5126, count: 3, type: 'VEC3' },
      { bufferView: 0, byteOffset: 72, componentType: 5126, count: 3, type: 'VEC2' },
    ],
  }));
}

// Three's data URI loader emits progress events; don't keep Node alive for Draco's idle timer.
globalThis.ProgressEvent ??= Event;
globalThis.window = { clearTimeout, setTimeout: (...args) => setTimeout(...args).unref() };
for (const x of [2, -2]) {
  test(`glTF scale [${x}, 3, 4] preserves outward normals and flips V in winding order`, async () => {
    const mesh = await loadMeshFromArrayBuffer(gltf([x, 3, 4]), 'hair.gltf', false);
    assert.deepEqual([...mesh.indices], x < 0 ? [0, 2, 1] : [0, 1, 2]);
    assert.deepEqual([...mesh.positions.slice(6)], [0, -4, 3]);
    const [a, b, c] = Array.from(mesh.indices, (i) => new Vector3().fromArray(mesh.positions, i * 3));
    const normal = b.sub(a).cross(c.sub(a)).normalize();
    assert.deepEqual([...mesh.vertexUv], [0, 0.75, 1, 0.5, 0, 0.25]);
    for (const [corner, i] of mesh.indices.entries()) {
      assert.ok(normal.dot(new Vector3().fromArray(mesh.normals, i * 3)) > 0.99999);
      assert.equal(mesh.triangleUv[2 * corner + 1], mesh.vertexUv[2 * i + 1]);
    }
  });
}

test('source compaction keeps split card corners and authored open-sheet winding', async () => {
  const sheet = encode(`v 0 0 0
v 1 0 0
v 0 2 0
v 0 -2 0
v 0 0 0
v 1 0 0
vt 0 0
vt 1 0
vt 0 1
vt 1 1
f 1/1 2/2 3/3
f 5/1 6/2 4/4`);
  const mesh = await loadMeshFromArrayBuffer(sheet, 'sheet.obj');
  assert.equal(mesh.diagnostics.repairedWindingTris, 0);
  assert.deepEqual([...mesh.indices], [0, 1, 2, 3, 4, 5]);
  assert.deepEqual(prepareMeshForSolver(mesh).indices, mesh.indices);
  const payload = prepareMeshForSolver({ ...mesh, sourceVertexIds: undefined, vertexCount: 7,
    positions: new Float32Array([...mesh.positions, 9, 9, 9]) });
  assert.equal(payload.vertexCount, 6);
  assert.equal(payload.originalVertexCount, 7);
  assert.deepEqual(payload.indices, mesh.indices);
  assert.deepEqual(payload.triangleUv, mesh.triangleUv);
  assert.throws(() => prepareMeshForSolver({ ...mesh, indices: new Int32Array([0, 1, 2, 3, 4, -1]) }), /index out of range/);
});

test('OBJ polygon fan and negative references retain their authored index topology for the solver', async () => {
  const quad = encode(`v 0 0 0
v 1 0 0
v 1 2 0
v 0 2 1
f -4 -3 -2 -1`);
  const mesh = await loadMeshFromArrayBuffer(quad, 'ribbon.obj');
  assert.equal(mesh.vertexCount, 6); // the display stream is still expanded
  const source = prepareMeshForSolver(mesh);
  assert.equal(source.vertexCount, 4);
  assert.deepEqual([...source.indices], [0, 1, 2, 0, 2, 3]);
});

test('glTF effective alpha keeps canvas row order, respects material mode, and bleeds RGB only', async (t) => {
  const pixels = new Uint8ClampedArray([0, 0, 0, 0, 180, 90, 60, 255, 70, 40, 20, 100, 180, 90, 60, 255]);
  const bitmap = { width: 2, height: 2, pixels };
  globalThis.self = { URL };
  globalThis.createImageBitmap = async () => bitmap;
  globalThis.document = {
    createElement(tag) {
      assert.equal(tag, 'canvas');
      let image;
      return { getContext: () => ({ drawImage: source => { image = source; },
        getImageData: () => ({ data: image.pixels }) }) };
    },
  };
  t.after(() => { delete globalThis.self; delete globalThis.document; delete globalThis.createImageBitmap; });
  const asset = (alphaMode, alphaCutoff, opacity) => {
    const json = JSON.parse(new TextDecoder().decode(gltf([1, 1, 1])));
    json.meshes[0].primitives[0].material = 0;
    json.materials = [{ alphaMode, alphaCutoff, pbrMetallicRoughness: {
      baseColorFactor: [1, 1, 1, opacity], baseColorTexture: { index: 0 },
    } }];
    json.images = [{ uri: 'data:image/png;base64,AA==' }];
    json.textures = [{ source: 0 }];
    return encode(JSON.stringify(json));
  };
  const load = async (mode, cutoff, opacity) =>
    (await loadMeshFromArrayBuffer(asset(mode, cutoff, opacity), 'mask.gltf')).baseColorTex.rgba8;
  const alpha = bytes => [...bytes].filter((_, i) => i % 4 === 3);
  assert.deepEqual(alpha(await load('OPAQUE', undefined, 0.2)), [255, 255, 255, 255]);
  assert.deepEqual(alpha(await load('MASK', 0, 1)), [255, 255, 255, 255]);
  const cutout = await load('MASK', 0.5, 1);
  assert.deepEqual(alpha(cutout), [0, 255, 100, 255]);
  assert.notDeepEqual([...cutout.slice(0, 3)], [0, 0, 0]);
  assert.deepEqual(alpha(await load('BLEND', undefined, 0.5)), [0, 128, 50, 128]);

  // glTF has no separate alphaMap. Add a Three alphaMap after parsing to exercise that branch.
  const parse = GLTFLoader.prototype.parseAsync;
  t.mock.method(GLTFLoader.prototype, 'parseAsync', async function (...args) {
    const result = await parse.apply(this, args);
    result.scene.traverse(obj => {
      if (!obj.material) return;
      const green = new Texture({ width: 2, height: 2,
        pixels: new Uint8ClampedArray([255, 255, 0, 255, 255, 64, 0, 255, 255, 128, 0, 255, 0, 255, 0, 255]) });
      green.flipY = false;
      obj.material.alphaMap = green;
    });
    return result;
  });
  assert.deepEqual(alpha(await load('BLEND', undefined, 0.5)), [0, 32, 25, 128]);
});

test('UE Alembic writes one guide-first ID range and linear control polygons', (t) => {
  const groom = {};
  for (const [kind, count] of [['guide', 2], ['render', 3]]) {
    groom[`${kind}Count`] = count;
    groom[`${kind}Offsets`] = Int32Array.from({ length: count + 1 }, (_, i) => i * 4);
    groom[`${kind}Positions`] = new Float32Array(count * 12);
    groom[`${kind}Radius`] = new Float32Array(count * 4);
    groom[`${kind}Color`] = new Float32Array(count * 16);
    groom[`${kind}RootUv`] = new Float32Array(count * 2);
    groom[`${kind}LockId`] = new Int32Array(count);
  }
  const leaf = t.mock.method(OgawaWriter.prototype, 'leaf');
  const samples = (name, Type) => leaf.mock.calls
    .filter((call) => call.arguments[0] === name)
    .map((call) => [...new Type(call.arguments[3].slice().buffer)]);
  exportGroomAlembic(groom);
  assert.deepEqual(samples('groom_id', Int32Array), [[0, 1], [2, 3, 4]]);
  assert.deepEqual(samples('nVertices', Int32Array), [[4, 4], [4, 4, 4]]);
  assert.deepEqual(samples('curveBasisAndType', Uint8Array), [[1, 0, 0, 0], [1, 0, 0, 0]]);
  leaf.mock.resetCalls();
  exportGroomAlembic(groom, true);
  assert.deepEqual(samples('groom_id', Int32Array), [[0, 1]]);
});

// Keep the production extensionless import used by Vite and the Python parity harness.
async function xgenModule() {
  const hooks = registerHooks({
    resolve(specifier, context, next) {
      return next(specifier === './alembicExport' ? './alembicExport.ts' : specifier, context);
    },
  });
  try { return await import('../src/xgenExport.ts'); } finally { hooks.deregister(); }
}

test('XGen resolves scene, raw, calibrated and custom units independently for head and facial hair', async () => {
  const { resolveXGenScaleCm } = await xgenModule();
  for (const facial of [false, true]) {
    const stats = { groom_mm_world: 0.002, world_units_per_mm: 0.008 };
    const groom = { facial, stats };
    const calibrated = { scaleMode: 'GROOM_CALIBRATED' };
    assert.equal(resolveXGenScaleCm(groom), 100);
    assert.equal(resolveXGenScaleCm(groom, { scaleMode: 'SCENE_METERS_TO_CM' }), 100);
    assert.equal(resolveXGenScaleCm(groom, { scaleMode: 'RAW_CM', customScaleCm: NaN }), 1);
    assert.equal(resolveXGenScaleCm(groom, calibrated), facial ? 12.5 : 50);
    assert.equal(resolveXGenScaleCm(groom, { scaleMode: 'CUSTOM', customScaleCm: 0.125 }), 0.125);
    assert.throws(() => resolveXGenScaleCm({ facial }, calibrated), /calibration.*solve/i);
    assert.throws(() => resolveXGenScaleCm(groom, { scaleMode: 'unknown' }), /scale mode/i);
    for (const bad of [undefined, null, '2', 0, -1, NaN, Infinity, -Infinity]) {
      const key = facial ? 'world_units_per_mm' : 'groom_mm_world';
      // Leave the other solver's calibration intact to detect accidental fallback.
      assert.throws(() => resolveXGenScaleCm({ facial, stats: { ...stats, [key]: bad } }, calibrated), /calibration/i);
      assert.throws(() => resolveXGenScaleCm(groom, { scaleMode: 'CUSTOM', customScaleCm: bad }), /customScaleCm/);
    }
  }
});

async function storedZipFiles(blob) {
  const bytes = Buffer.from(await blob.arrayBuffer());
  const files = new Map();
  let pos = 0;
  while (bytes.readUInt32LE(pos) === 0x04034b50) {
    assert.equal(bytes.readUInt16LE(pos + 8), 0, 'expected a stored ZIP entry');
    const nameEnd = pos + 30 + bytes.readUInt16LE(pos + 26);
    const start = nameEnd + bytes.readUInt16LE(pos + 28);
    const end = start + bytes.readUInt32LE(pos + 18);
    files.set(bytes.toString('utf8', pos + 30, nameEnd), bytes.subarray(start, end));
    pos = end;
  }
  assert.equal(bytes.readUInt32LE(pos), 0x02014b50);
  return files;
}

test('XGen ZIP bakes the same scale and Maya basis into strand CVs, diameters and scalp vertices', async () => {
  const { exportXGenBundleZip, xgenHeightWorld } = await xgenModule();
  const groom = {
    stats: { groom_mm_world: 0.002, world_units_per_mm: 0.008 },
    scalpVertexCount: 3, scalpTriangleCount: 1, scalpIndices: new Int32Array([0, 1, 2]),
    scalpPositions: new Float32Array([1, 2, 3, 4, 2, 3, 1, 5, 2]),
    scalpUv: new Float32Array([0, 0, 1, 0, 0, 1]),
  };
  for (const prefix of ['guide', 'render']) {
    groom[prefix + 'Count'] = 1;
    groom[prefix + 'PointCount'] = 2;
    groom[prefix + 'Offsets'] = new Int32Array([0, 2]);
    groom[prefix + 'Positions'] = new Float32Array([1, 2, 3, 2, 6, prefix === 'guide' ? 7 : 8]);
    groom[prefix + 'Radius'] = new Float32Array([0.03125, 0.015625]);
    groom[prefix + 'Color'] = new Float32Array(8).fill(1);
    groom[prefix + 'RootUv'] = new Float32Array(2);
    groom[prefix + 'LockId'] = new Int32Array(1);
  }
  assert.equal(xgenHeightWorld(groom), 6, 'combined source Z spans scalp to highest tip');
  for (const facial of [false, true]) {
    groom.facial = facial;
    for (const profile of ['XGEN_GUIDES', 'XGEN_INTERACTIVE']) {
      for (const [options, scale] of [
        [{}, 100], [{ scaleMode: 'RAW_CM' }, 1],
        [{ scaleMode: 'GROOM_CALIBRATED' }, facial ? 12.5 : 50],
        [{ scaleMode: 'CUSTOM', customScaleCm: 2.75 }, 2.75],
      ]) {
        const { blob, filename } = exportXGenBundleZip(groom, 'Scale', profile, options);
        const stem = filename.slice(0, -4);
        const files = await storedZipFiles(blob);
        const curves = files.get(stem + '.abc');
        const scalp = files.get(stem + '_scalp.abc');
        const scaled = values => Buffer.from(Float32Array.from(values, n => n * scale).buffer);
        assert.ok(curves.includes(scaled([1, 3, -2, 2, profile === 'XGEN_GUIDES' ? 7 : 8, -6])), 'curve positions');
        assert.ok(curves.includes(scaled([0.0625, 0.03125])), 'curve diameters');
        assert.ok(scalp.includes(scaled([1, 3, -2, 4, 3, -2, 1, 2, -5])), 'scalp positions');
      }
    }
  }
  assert.throws(() => exportXGenBundleZip(groom, 'Scale', 'XGEN_GUIDES', { scaleMode: 'CUSTOM' }), /customScaleCm/);
});

function classicFixture(paths, strip = 0) {
  const offsets = [0];
  for (const path of paths) offsets.push(offsets.at(-1) + path.length);
  const count = offsets.at(-1);
  const groom = {
    guideCount: paths.length, guidePointCount: count, guideOffsets: Int32Array.from(offsets),
    guidePositions: Float32Array.from(paths.flat(2)), guideLockId: new Int32Array(paths.length),
    guideRootUv: new Float32Array(2 * paths.length),
    guideRadius: Float32Array.from({ length: count }, (_, i) => (count - i) / 128),
    guideColor: Float32Array.from({ length: 4 * count }, (_, i) => Math.floor(i / 4) / 128),
  };
  if (strip) {
    const vertices = Array.from({ length: strip+1 }, (_, x) => [x, 0, 0, x, 1, 0]).flat();
    const faces = Array.from({ length: strip }, (_, i) => [0, 2, 3, 0, 3, 1].map(j => j + 2*i)).flat();
    Object.assign(groom, {
      scalpVertexCount: vertices.length / 3, scalpTriangleCount: faces.length / 3,
      scalpPositions: Float32Array.from(vertices), scalpIndices: Int32Array.from(faces),
      scalpUv: new Float32Array(vertices.length / 3 * 2),
    });
  }
  return groom;
}

function captureClassic(t, build) {
  const leaf = t.mock.method(OgawaWriter.prototype, 'leaf');
  return (groom, options = {}) => {
    leaf.mock.resetCalls();
    build(groom, 'XGEN_GUIDES', 'Hair', 1, options);
    const values = (name, Type = Float32Array) => leaf.mock.calls
      .filter(call => call.arguments[0] === name)
      .map(call => [...new Type(call.arguments[3].slice().buffer)]);
    return { ids: values('groom_id', Int32Array).flat(), xyz: values('P'), width: values('width'), rgb: values('groom_color') };
  };
}

// Independent de Boor evaluation on the clamped knot vector, in Maya Y-up space.
function minCubicHeight(xyz) {
  const n = xyz.length / 3, spans = n - 3;
  const knot = i => Math.max(0, Math.min(spans, i - 3));
  let lowest = Infinity;
  for (let i = 0; i <= 4096; i++) {
    const u = spans*i/4096, first = Math.min(Math.floor(u), spans-1);
    const d = [0, 1, 2, 3].map(j => xyz[3*(first+j)+1]);
    for (let r = 1; r <= 3; r++) for (let j = 3; j >= r; j--) {
      const left = knot(first+j), right = knot(first+j+4-r);
      const a = (u-left) / (right-left);
      d[j] = (1-a)*d[j-1] + a*d[j];
    }
    lowest = Math.min(lowest, d[3]);
  }
  return lowest;
}

test('Classic filters coincident plait shafts across distinct pins, even below the cap', async t => {
  const { buildXGenCurvesAbcBytes } = await xgenModule();
  const read = captureClassic(t, buildXGenCurvesAbcBytes);
  const lane = (start, x) => Array.from({length:20}, (_,i) =>
    [x+(start-x)*Math.max(1-5*i/19,0), .4, 14*i/19]);
  const groom = Object.assign(classicFixture([lane(.3,.5),lane(.6,.55),lane(1.4,1.45),lane(2.4,2.4)],3), {
    guideBraidBundle: new Int32Array(4).fill(4), guideUpdoRegion: new Int32Array(4).fill(2),
  });
  for (const maxCurves of [3,320]) {
    const { ids } = read(groom, { maxCurves, guideCvCount:12 });
    assert.equal(ids.length,3);
    assert.equal(ids.filter(i => i < 2).length,1);
    assert.ok(ids.includes(2) && ids.includes(3));
  }
  assert.deepEqual(read(groom, { maxCurves:0, guideCvCount:0 }).ids, [0,1,2,3]);
});

test('Classic restores a longer follower without folding back the tip handle', async t => {
  const { buildXGenCurvesAbcBytes } = await xgenModule();
  const read = captureClassic(t, buildXGenCurvesAbcBytes);
  const path = x => Array.from({length:28}, (_,i) => [x+.6*Math.sin(5*i/27),.4,14*i/27]);
  const master = path(.5), neighbor = path(2.5);
  const witness = master.map(([x,y,z],i) => [x+.45*Math.sin(12*i/27),y,z+2.8*i/27]);
  const groom = Object.assign(classicFixture([master,neighbor],3), {
    guideLockId: Int32Array.of(4,8), guideScalpGatherEnd: Int32Array.of(1,1),
    renderLockId: Int32Array.of(4,4,8), renderOffsets: Int32Array.of(0,28,56,84),
    renderPositions: Float32Array.from([witness,witness,neighbor].flat(2)),
  });
  const q = read(groom,{maxCurves:320,guideCvCount:28}).xyz[0];
  assert.ok(Math.abs(q[30]-master[10][0]) > .1);
  assert.equal(q.at(-5),Math.fround(master.at(-2)[2]));
  assert.equal(q.at(-2),14);
  for (let i = 4; i < q.length; i+=3) assert.ok(q[i] > q[i-3]);
});

test('XGen Classic fits evaluated cubic launches with pinned endpoints, ray and scalp clearance', async t => {
  const { buildXGenCurvesAbcBytes } = await xgenModule();
  const read = captureClassic(t, buildXGenCurvesAbcBytes);
  const path = [[0, 0], [.01, .1], [.1, .2], [.55, .02], [.85, .01], [1, .01], [1.4, .04],
    [2, .02], [2.5, .01], [3, .1], [6, 1], [11, 2], [16, 3], [20, 2], [22, 1]].map(([x,z]) => [x, .25, z]);
  const groom = classicFixture([path], 4);
  assert.equal(read(groom).xyz[0].length, 3 * path.length);
  const long = Array.from({ length: 36 }, (_, i) => [i*.2, Math.sin(i*.6), i*.15]);
  assert.equal(read(classicFixture([long])).xyz[0].length, 3 * 24);
  for (const count of [4, 8, 10]) {
    const options = { guideCvCount: count };
    const { xyz: [q], width: [w], rgb: [rgb] } = read(groom, options);
    assert.equal(q.length, 3 * count);
    assert.deepEqual(q.slice(0, 3), [0, 0, -.25]);
    assert.deepEqual(q.slice(-3), [22, 1, -.25]);
    assert.ok(q[4] > 0 && Math.hypot(q[3], q[4]) <= 1.200001);
    assert.ok(Math.abs(q[3]/q[4] - .1) < 1e-6);
    if (count > 4) assert.ok(minCubicHeight(read(classicFixture([path]), options).xyz[0]) < -.02);
    assert.ok(minCubicHeight(q) >= -1e-5);
    for (let i = 0; i < count; i++) {
      assert.ok(!i || w[i] < w[i-1]);
      assert.ok(Math.abs(w[i] / 2 + rgb[3*i] - path.length / 128) < 1e-7);
    }
  }
  const full = read(groom, { maxCurves: 0, guideCvCount: 0 });
  assert.deepEqual(full.xyz[0], [...Float32Array.from(path.flatMap(([x,y,z]) => [x,z,-y]))]);
  for (const n of [3, 12]) {
    const straight = classicFixture([Array.from({ length: n }, (_, i) => [i*i, .25, 1])]);
    const k = n === 3 ? 2 : 5;
    assert.deepEqual(read(straight, { guideCvCount: k }).xyz[0],
      Array.from({ length: k }, (_, i) => [(n-1)**2*i/(k-1), 1, -.25]).flat());
  }
});

test('XGen Classic protects structural layers and encodes face regions before Maya interpolation', async t => {
  const { exportXGenBundleZip, buildXGenCurvesAbcBytes } = await xgenModule();
  const paths = [-1,-1,1,1,1,1,1,1].map((sign, i) => [[i+.5,.25,0], [i+.5+sign,.25,.1]]);
  for (const x of [8.5, 9.5]) paths.push([[x,.25,0], [x,.25,.1], [9,.25,1], [9,.25,3]]);
  const groom = Object.assign(classicFixture(paths, 10), {
    guideUpdoRegion: Int32Array.of(0,0,0,0,1,2,2,-1,-1,-1),
    guideBraidBundle: Int32Array.of(-1,-1,-1,-1,-1,7,9,-1,-1,-1),
    guideForegroundTier: Int32Array.of(0,0,0,0,0,0,0,2,0,0),
    guideScalpGatherEnd: Int32Array.of(0,0,0,0,0,0,0,0,2,2),
    guideRootTriangle: Int32Array.from(paths, (_, i) => 2*i),
  });
  const objects = t.mock.method(OgawaWriter.prototype, 'object');
  const { blob } = exportXGenBundleZip(groom, 'Layered', 'XGEN_GUIDES', { scaleMode: 'RAW_CM' });
  const files = await storedZipFiles(blob);
  const script = files.get('Layered_xgen_guides_maya_xgen.py').toString();
  const layout = script.split('\n').find(line => line.startsWith('CLASSIC_LAYOUT ='));
  const topology = Buffer.from(Int32Array.from(Array.from({ length: 20 }, (_, i) =>
    [3, ...groom.scalpIndices.slice(3*i, 3*i+3).sort()]).flat()).buffer);
  assert.ok(layout.startsWith('CLASSIC_LAYOUT = ((20, ' + crc32(topology) + '), '));
  assert.match(layout, /\('base_hair', \[1, 2, 3, 4\], \[1, 1, 2, 2\], \[\(4, 1\), \(4, 2\), \(12, 0\)\]\)/);
  const childNames = name => objects.mock.calls.findLast(c => c.arguments[0] === name).arguments[3].map(({ header }) => {
    const b = Buffer.from(header);
    return b.toString('utf8', 4, 4+b.readUInt32LE());
  });
  assert.deepEqual(childNames('AnyHair_XGen_Layered_curves'),
    ['base_hair', 'braid_01', 'braid_02', 'bun', 'fringe', 'tail_01']);
  assert.deepEqual(childNames('tail_01'), ['guide_0009', 'guide_0010']);
  assert.ok(script.includes('"${DESC}/paintmaps/anyhairRegions"'));
  assert.ok(script.includes('b"Ptex"'));
  assert.match(script, /xg\.setAttr\("regionMap"[\s\S]*xg\.setAttr\("regionMask", "1\.0"/);
  assert.match(script, /_region_map\(xg, palette, description, scalp_transform, counts, labels\)\s+if not xg\.initInterpolation/);
  const read = captureClassic(t, buildXGenCurvesAbcBytes);
  const picks = read(groom, { maxCurves: 6 }).ids;
  assert.equal(picks.length, 6);
  assert.deepEqual(picks.slice(1,5), [4,5,6,7]);
  assert.throws(() => read({ ...groom, guideRootTriangle: Int32Array.of(1) }), /one integer per guide/);
  const partial = classicFixture([0,1,2].map(x => [[x,0,0],[x,0,.4],[1,0,1],[1,0,2],[x,0,3],[x,0,4]])
    .concat([[[3,0,0],[3,0,1]]]));
  partial.guideSourceComponent = Int32Array.of(0,0,0,1);
  read(partial);
  assert.deepEqual(childNames('Hair'), ['base_hair', 'tail_01']);
});

test('XGen separates loops sharing a scalp face and weights locks only with unambiguous followers', async () => {
  const { exportXGenBundleZip } = await xgenModule();
  const paths = [.4, .7, 1.6, 2.6].map((x, i) => {
    const bend = i === 1 ? -5 : 5;
    return [[x,.1,0],[x,.1,1],[x,.1,3],[x,.1,6],[x+bend,.1,9],[x+bend,.1,12],[x,.1,15]];
  });
  const groom = Object.assign(classicFixture(paths, 3), {
    guideLockId: Int32Array.of(3, 6, 9, 12),
    renderLockId: Int32Array.of(3, 3, 3, 3, 6, 6, 9, 12),
    guideForegroundTier: Int32Array.of(2, 2, 1, 0),
  });
  const script = async () => {
    const { blob } = exportXGenBundleZip(groom, 'Locks', 'XGEN_GUIDES', { scaleMode: 'RAW_CM' });
    return (await storedZipFiles(blob)).get('Locks_xgen_guides_maya_xgen.py').toString();
  };
  const supported = await script();
  assert.match(supported, /CLASSIC_LAYOUT = .*'fringe', \[1\].*'fringe_part_02', \[2\].*'fringe_under', \[3\]/);
  assert.match(supported, /CLASSIC_DENSITY = \{.*'fringe': .*'fringe_part_02': .*'fringe_under': /);
  groom.guideLockId[1] = 3;
  assert.match(await script(), /CLASSIC_DENSITY = None/);
});

test('XGen Classic uses surface distance and stem flow, falling back to root and tip without a scalp', async t => {
  const { buildXGenCurvesAbcBytes } = await xgenModule();
  const read = captureClassic(t, buildXGenCurvesAbcBytes);
  const paths = Array.from({ length: 8 }, (_, i) => {
    const x = (i < 6 ? i : 0) + .5, z = i === 6 ? .01 : 0;
    return [[x,.25,z], [x, i === 2 ? .15 : .35, z+.2], [x, i === 2 ? -1000 : 2, z+.3]];
  });
  const groom = classicFixture(paths, 6);
  groom.scalpPositions = Float32Array.of(...groom.scalpPositions, 0,0,.01, 1,0,.01, 1,1,.01);
  groom.scalpIndices = Int32Array.of(...groom.scalpIndices, 14,15,16);
  groom.scalpTriangleCount++;
  groom.scalpVertexCount += 3;
  const pick = maxCurves => read(groom, { maxCurves }).ids;
  assert.deepEqual(pick(2), [0,6]);
  assert.deepEqual(pick(3), [0,5,6]);
  assert.ok(!pick(4).includes(2));
  assert.deepEqual(pick(7), [0,1,2,3,4,5,6]);
  assert.deepEqual(read(classicFixture(paths), { maxCurves: 2 }).ids, [0,2]);
  const shared = classicFixture([paths[0], paths[1], paths[0]], 3);
  shared.guideUpdoRegion = Int32Array.of(0,0,1);
  assert.deepEqual(read(shared, { maxCurves: 2 }).ids, [1,2]);
});

test('XGen worker copies only guide rows, transfers signed columns and accepts missing getters', async t => {
  const base = 'https://xgen-wasm.invalid/';
  const hooks = registerHooks({
    resolve(url, context, next) {
      if (!url.startsWith(base)) return next(url, context);
      return { shortCircuit: true, url: 'data:text/javascript,export default () => self.wasm' };
    },
  });
  t.after(() => { hooks.deregister(); delete globalThis.self; });
  t.mock.method(WebAssembly, 'Memory', function () { throw new TypeError('wasm32'); });
  const memory = new SharedArrayBuffer(2048);
  const heap = new Int32Array(memory);
  const wasm = {
    HEAP32: heap, HEAPU8: new Uint8Array(memory), HEAPU32: new Uint32Array(memory), HEAPF32: new Float32Array(memory),
    _mtg_wasm_last_error: () => 0, _mtg_wasm_gpu_physics_layout: () => 1,
    _mtg_wasm_solve: () => 12, _mtg_wasm_destroy: () => heap.fill(0, 32, 64),
    _mtg_wasm_stats_json_ptr: () => 64, _mtg_wasm_stats_json_len: () => 2,
    _mtg_wasm_curve_count: () => 3, _mtg_wasm_guide_count: () => 2, _mtg_wasm_render_count: () => 1,
    _mtg_wasm_curve_offsets: () => 4, _mtg_wasm_pack_gpu_budgeted: () => 0,
  };
  heap.set([0, 2, 4, 6], 1);
  wasm.HEAPU8.set(new TextEncoder().encode('{}'), 64);
  for (const key of ['frame_front_axis', 'frame_origin_x', 'frame_origin_y', 'frame_origin_z', 'frame_scale',
    'gpu_point_count', 'gpu_curve_count', 'gpu_strip_index_count', 'gpu_guide_line_floats', 'gpu_xpbd_guide_count',
    'scalp_vertex_count', 'scalp_triangle_count', 'elapsed_ms', 'gpu_ref_r', 'gpu_ref_g', 'gpu_ref_b',
    'gpu_tip_radius_world']) wasm['_mtg_wasm_' + key] = () => 0;
  for (const key of ['gpu_parent_pts', 'gpu_shade_pts', 'gpu_links', 'gpu_curves_meta', 'gpu_strip_indices',
    'gpu_density_counts', 'gpu_guide_lines', 'gpu_xpbd_guides', 'gpu_xpbd_skin_binds', 'point_positions_xyz',
    'point_radius', 'point_source_color_rgba', 'curve_root_uv', 'curve_lock_id', 'scalp_positions_xyz',
    'scalp_triangle_indices', 'scalp_vertex_uv']) wasm['_mtg_wasm_' + key] = () => 512;
  const messages = [];
  globalThis.self = { crossOriginIsolated: true, wasm, postMessage: (msg, transfer) => messages.push({ msg, transfer }) };
  await import('../src/solver.worker.ts?xgen-columns');
  const columns = ['foreground_tier', 'updo_region', 'braid_bundle', 'source_component', 'scalp_gather_end', 'root_triangle'];
  for (const mode of ['legacy', 'partial', 'full']) {
    columns.forEach((key, i) => {
      heap.set([-1, i+4, 999], 32+3*i);
      if (mode !== 'legacy') wasm['_mtg_wasm_curve_' + key] = () => mode === 'partial' && i ? 0 : 128+12*i;
    });
    await self.onmessage({ data: { id: 1, wasmBaseUrl: base, mesh: { baseColorLinear: [1,1,1] },
      params: { strandCount: 1, tipRadiusMm: .028 } } });
    const { msg, transfer } = messages.at(-1);
    assert.equal(msg.type, 'done', msg.error);
    columns.forEach((key, i) => {
      const field = 'guide' + key.replace(/(^|_)(.)/g, (_, sep, ch) => ch.toUpperCase());
      const column = msg.groom[field];
      if (mode === 'legacy' || (mode === 'partial' && i)) return assert.equal(column, undefined);
      assert.deepEqual(column, Int32Array.of(-1, i+4));
      assert.ok(transfer.includes(column.buffer));
      assert.ok(column.buffer instanceof ArrayBuffer);
    });
  }
});

test('worker rejects ABI mismatch before pointer access, accepts 101 and legacy exports', async (t) => {
  const messages = [];
  globalThis.self = { crossOriginIsolated: true, postMessage: (m) => messages.push(m) };
  // Substitute only the Emscripten factory. Exercise the real worker initialization and error path.
  const base = 'https://wasm.invalid/';
  const hooks = registerHooks({
    resolve(url, context, next) {
      if (!url.startsWith(base)) return next(url, context);
      return { shortCircuit: true, url: 'data:text/javascript,export default opts => self.factory(opts)' };
    },
  });
  t.after(() => { hooks.deregister(); delete globalThis.self; });
  const run = () => self.onmessage({ data: { id: 1, wasmBaseUrl: base, params: {} } });
  await import('../src/solver.worker.ts');
  const wrongVersion = t.mock.fn(() => 100);
  self.factory = () => ({ _mtg_wasm_abi_version: wrongVersion });
  await run();
  const error = messages.at(-1).error;
  assert.match(error, /ABI version mismatch.*101.*100.*build_wasm\.py/i);
  assert.match(formatAppError('solve', error), /101.*100/);
  assert.equal(wrongVersion.mock.callCount(), 1);

  // A compatible module must advance through the pointer check to the independent GPU layout guard.
  for (const version of [101, undefined]) {
    if (version === undefined) await import('../src/solver.worker.ts?legacy'); // fresh module cache
    self.factory = ({ mainScriptUrlOrBlob }) => ({
      _mtg_wasm_abi_version: version === undefined ? undefined : () => version,
      _mtg_wasm_last_error: () => mainScriptUrlOrBlob.includes('_64.js') ? 0n : 0,
      _mtg_wasm_gpu_physics_layout: () => 0,
    });
    await run();
    assert.match(messages.at(-1).error, /WebGPU groom packing mismatch/);
  }
});

for (const is64 of [false, true]) {
  test(`Cards worker copies/transfers geometry and XPBD ${is64 ? 'wasm64 bigint' : 'wasm32 number'} streams and retires owners`, async (t) => {
    const base = 'https://cards-wasm.invalid/';
    // Exercise both ABI branches even when this Node build lacks real Memory64.
    t.mock.method(WebAssembly, 'Memory', function () {
      if (!is64) throw new TypeError('test wasm32 browser');
    });
    const hooks = registerHooks({
      resolve(url, context, next) {
        if (!url.startsWith(base)) return next(url, context);
        assert.match(url, /v=v1_4_3_20261229_019f00f2c4$/);
        return { shortCircuit: true, url: 'data:text/javascript,export default opts => self.factory(opts)' };
      },
    });
    const memory = new SharedArrayBuffer(512 * 1024);
    const bytes = new Uint8Array(memory), floats = new Float32Array(memory), indices = new Uint32Array(memory);
    const ptr = x => is64 ? BigInt(x) : x;
    const scalars = { vertex_count: 3, index_count: 3, card_count: 1, tile_count: 1, output_flags: 2,
      triangle_budget: 5000, plane_count: 1, frame_front_axis: 3,
      frame_origin_x: 0, frame_origin_y: 1, frame_origin_z: 2, frame_scale: 1, meters_per_world_unit: 1,
      groom_mm_world: 0.001, stage02_ms: 21, backend_ms: 12, atlas_ms: 3 };
    const streams = { positions: 4096, normals: 4200, tangents: 4300, uvs: 4400, colors: 4500, indices: 4600,
      xpbd_guides: 5120, xpbd_skin_binds: 6400, collider_params: 6656 };
    const guides = Float32Array.from({ length: 2 * 16 * 8 }, (_, i) => i / 16);
    const binds = new Float32Array([0, 0, 1, 0, 1, 2, 3, 0, 1, 7.25, 0.5, 1, -1, 0, 2, 0, 1, 15, 0, 1, 4, 5, 6, 0]);
    const collider = [1, 2, 3, 4, 5, 6, 7, -8, 9, 10, 11, 12, 13, 14, 15, 1];
    const plane = { semantic: 0x201, width: 256, height: 256, row_order: 0, byte_count: 256 * 256 * 4 };
    let events = [], allocations = [], messages = [], behavior = 'success', style = 2;
    globalThis.self = {
      crossOriginIsolated: true,
      location: { origin: 'https://studio.invalid' },
      postMessage(msg, transfer) {
        if (msg.type === 'cardsDone') {
          assert.equal(transfer.length, 9);
          assert.ok(transfer.includes(msg.cards.xpbdGuides.buffer));
          assert.ok(transfer.includes(msg.cards.xpbdSkinBinds.buffer));
          assert.ok(transfer.every(x => x instanceof ArrayBuffer));
          assert.equal(events.at(-1), 'freeSession');
          messages.push(structuredClone(msg, { transfer }));
        } else messages.push(msg);
      },
      factory({ mainScriptUrlOrBlob }) {
        assert.equal(mainScriptUrlOrBlob.includes('_64.js'), is64);
        const mod = { HEAPU8: bytes, HEAPF32: floats, HEAPU32: indices, HEAP32: new Int32Array(memory),
          _mtg_wasm_abi_version: () => 101, _mtg_wasm_last_error: () => ptr(0),
          _mtg_wasm_cards_layout: () => behavior === 'stale' ? 1 : 2,
          _mtg_wasm_cards_style_mode: () => style,
          _mtg_wasm_cards_material_mode: () => style,
          _mtg_wasm_cards_xpbd_guide_count(p) {
            assert.equal(p, ptr(8192));
            return behavior === 'rigid' ? 0 : behavior === 'overBudget' ? 1801 : 2;
          },
          _mtg_wasm_alloc(n) {
            assert.equal(typeof n, 'number');
            if (behavior === 'allocOOM' && allocations.length) return ptr(0);
            const p = ptr(64 + allocations.length * 128);
            allocations.push(p);
            return p;
          },
          _mtg_wasm_free_buf(p) { events.push(['freeInput', p]); },
          _mtg_wasm_solve_cards_v2(...args) {
            assert.equal(args.length, 34);
            for (const [i, arg] of args.entries()) {
              assert.equal(typeof arg, is64 && [2, 3, 4, 5, 9, 12, 18, 19].includes(i) ? 'bigint' : 'number');
            }
            assert.deepEqual(args.slice(20), [3, 0, 0, 2, 1, 1, 1.5, style, 0, 5000, 256, 256, 1, 0]);
            return ptr(behavior === 'nativeOOM' ? 0 : 8192);
          },
          _mtg_wasm_free_cards_v2(p) {
            assert.equal(p, ptr(8192));
            bytes.fill(0, streams.xpbd_guides, streams.collider_params + 64); // invalidate all borrowed XPBD views
            events.push('freeSession');
          },
          _mtg_wasm_cards_out_of_memory: () => Number(behavior === 'nativeOOM'),
          _mtg_wasm_cards_last_error: () => ptr(0),
          _mtg_wasm_cards_plane_pixels_ptr: () => ptr(16384),
        };
        for (const [name, value] of Object.entries(scalars)) mod[`_mtg_wasm_cards_${name}`] = () => value;
        for (const [name, value] of Object.entries(streams)) mod[`_mtg_wasm_cards_${name}`] = p => {
          assert.equal(p, ptr(8192));
          if (behavior === 'rigid' && name === 'xpbd_guides') return ptr(0);
          if (behavior === 'shortBinds' && name === 'xpbd_skin_binds') return ptr(memory.byteLength - binds.byteLength + 4);
          return ptr(value);
        };
        for (const [name, value] of Object.entries(plane)) mod[`_mtg_wasm_cards_plane_${name}`] =
          () => behavior === 'badPlane' && name === 'row_order' ? 1 : value;
        return mod;
      },
    };
    t.after(() => { hooks.deregister(); delete globalThis.self; });
    await import(`../src/solver.worker.ts?cards-${is64}`);
    assert.equal(messages[0].tag, 'v1_4_3_20261229_019f00f2c4');
    floats.set([1, 2, 3], streams.positions / 4);
    floats.set([0.2, 0.8], streams.uvs / 4);
    indices.set([0, 1, 2], streams.indices / 4);
    bytes.set([1, 2, 3, 4], 16384);
    bytes.set([4, 3, 2, 1], 16384 + 255 * 256 * 4);
    const mesh = { vertexCount: 3, triangleCount: 1, originalVertexCount: 3, positions: new Float32Array(9),
      indices: new Int32Array([0, 1, 2]), triangleUv: new Float32Array(6), vertexColors: null,
      baseColorTex: null, normalTex: null, baseColorLinear: [0.1, 0.2, 0.3] };
    const run = async (mode, styleMode = 2) => {
      events = []; allocations = []; messages = []; behavior = mode; style = styleMode;
      floats.set(guides, streams.xpbd_guides / 4);
      floats.set(binds, streams.xpbd_skin_binds / 4);
      floats.set(collider, streams.collider_params / 4);
      if (mode === 'rigid') {
        floats[streams.collider_params / 4 + 15] = 0;
        for (let i = 0; i < 3; ++i) floats.set([-1, 0, 1, 0, i, 0, 0, 0], streams.xpbd_skin_binds / 4 + i * 8);
      }
      await self.onmessage({ data: { type: 'solveCards', id: 7, mesh, headMesh: null, wasmBaseUrl: base,
        params: { frontAxis: 3, partingMode: 0, seed: 0, flowPrecision: 2, threadMode: 'single', volumeLoft: 1,
          headClearanceMm: 1.5, styleMode, triangleBudget: 5000, atlasWidth: 256, atlasHeight: 256, tileCount: 1 },
      } });
      assert.deepEqual(events.filter(Array.isArray), allocations.map(p => ['freeInput', p]).reverse());
      return messages.at(-1);
    };
    const done = await run('success');
    assert.equal(done.type, 'cardsDone');
    assert.equal(done.id, 7);
    assert.deepEqual([...done.cards.positions.slice(0, 3)], [1, 2, 3]);
    assert.deepEqual([...done.cards.indices], [0, 1, 2]);
    assert.deepEqual([...done.cards.uvs.slice(0, 2)], [...new Float32Array([0.2, 0.8])]);
    assert.deepEqual([...done.cards.atlasPlanes[0].rgba8.slice(0, 4)], [1, 2, 3, 4]);
    assert.deepEqual([...done.cards.atlasPlanes[0].rgba8.slice(255 * 256 * 4, 255 * 256 * 4 + 4)], [4, 3, 2, 1]);
    assert.equal(done.cards.atlasPlanes[0].rowOrder, 0);
    assert.equal(done.cards.stats.wasmMode, is64 ? 'wasm64' : 'wasm32');
    const anime = await run('success', 1);
    assert.equal(anime.type, 'cardsDone');
    assert.equal(anime.cards.stats.styleMode, 1);
    assert.equal(done.cards.stats.styleMode, 2);
    for (const cards of [done.cards, anime.cards]) {
      assert.equal(cards.xpbdGuideCount, 2);
      assert.deepEqual(cards.xpbdGuides, guides);
      assert.deepEqual(cards.xpbdSkinBinds, binds);
      assert.equal(cards.xpbdSkinBinds.length, cards.stats.vertexCount * 8);
      assert.deepEqual(cards.collider, {
        headCenter: [1, 2, 3], skullRadius: 4, headRadii: [5, 6, 7], neckZBottom: -8,
        neckCenterXY: [9, 10], neckTopRadiiXY: [11, 12], neckBottomRadiiXY: [13, 14], neckZTop: 15,
      });
    }
    const rigid = (await run('rigid', 1)).cards;
    assert.equal(rigid.collider, null);
    assert.equal(rigid.xpbdGuideCount, 0);
    assert.equal(rigid.xpbdGuides.length, 0);
    assert.deepEqual([...rigid.xpbdSkinBinds.slice(-8)], [-1, 0, 1, 0, 2, 0, 0, 0]);
    assert.match((await run('stale')).error, /Cards v2 unavailable or ABI mismatch/);
    assert.equal(allocations.length, 0);
    assert.match((await run('overBudget')).error, /XPBD guide count/);
    assert.equal(events.at(-1), 'freeSession');
    assert.match((await run('shortBinds')).error, /memory range out of bounds/);
    assert.equal(events.at(-1), 'freeSession');
    assert.equal((await run('allocOOM')).code, 'WASM_OUT_OF_MEMORY');
    assert.equal((await run('nativeOOM')).code, 'WASM_OUT_OF_MEMORY');
    assert.match((await run('badPlane')).error, /atlas plane descriptor/);
    assert.equal(events.at(-1), 'freeSession');
  });
}

const atlasSignature = [137, 80, 78, 71, 13, 10, 26, 10];
const cardsLook = { alphaMode: 'mask', alphaCutoff: 0.35, normalStrength: 1.45, roughness: 0.38 };
const makeCardsFixture = () => ({
  positions: new Float32Array([0, 2, 1, 1, 2, 1, 0, 2, 4]),
  normals: new Float32Array([0, -1, 0, 0, -1, 0, 0, -1, 0]),
  tangents: new Float32Array([0, 0, 1, -1, 0, 0, 1, -1, 0, 0, 1, -1]),
  uvs: new Float32Array([0.125, 0.75, 0.875, 0.75, 0.125, 0.25]),
  colors: new Float32Array(12).fill(0.5),
  indices: new Uint32Array([0, 1, 2]),
  stats: { vertexCount: 3, indexCount: 3, materialMode: 2 },
  atlasPlanes: [
    { semantic: 0x201, width: 1, height: 2, rowOrder: 0, rgba8: new Uint8Array([1, 2, 3, 4, 65, 66, 67, 68]) },
    { semantic: 0x202, width: 1, height: 2, rowOrder: 0, rgba8: new Uint8Array([123, 45, 251, 64, 140, 249, 250, 129]) },
    { semantic: 0x203, width: 1, height: 2, rowOrder: 0, rgba8: new Uint8Array(8).fill(4) },
  ],
});

async function parseCardsGlb(blob) {
  assert.equal(blob.type, 'model/gltf-binary');
  const raw = Buffer.from(await blob.arrayBuffer());
  assert.equal(raw.readUInt32LE(0), 0x46546c67);
  assert.equal(raw.readUInt32LE(4), 2);
  assert.equal(raw.readUInt32LE(8), raw.length);
  const jsonLength = raw.readUInt32LE(12);
  assert.equal(jsonLength % 4, 0);
  assert.equal(raw.toString('ascii', 16, 20), 'JSON');
  const binHeader = 20 + jsonLength;
  const json = JSON.parse(raw.toString('utf8', 20, binHeader));
  const binLength = raw.readUInt32LE(binHeader);
  assert.equal(binLength % 4, 0);
  assert.equal(raw.toString('ascii', binHeader + 4, binHeader + 8), 'BIN\0');
  const bin = raw.subarray(binHeader + 8);
  assert.equal(binLength, bin.length);
  assert.equal(binLength, json.buffers[0].byteLength);
  const view = i => {
    const { byteOffset, byteLength } = json.bufferViews[i];
    assert.equal(byteOffset % 4, 0);
    assert.ok(byteOffset + byteLength <= bin.length);
    return bin.subarray(byteOffset, byteOffset + byteLength);
  };
  return { raw, json, view };
}

function pngPixels(png) {
  assert.deepEqual([...png.subarray(0, 8)], atlasSignature);
  const ihdrWidth = png.readUInt32BE(16), height = png.readUInt32BE(20);
  const chunks = [];
  for (let at = 8; at < png.length;) {
    const length = png.readUInt32BE(at);
    if (png.toString('ascii', at + 4, at + 8) === 'IDAT') chunks.push(png.subarray(at + 8, at + 8 + length));
    at += length + 12;
  }
  const decompressed = inflateSync(Buffer.concat(chunks));
  const stride = ihdrWidth * 4 + 1;
  assert.equal(decompressed.length, stride * height);
  return Buffer.concat(Array.from({ length: height }, (_, i) => {
    const start = i * stride;
    assert.equal(decompressed[start], 0);
    return decompressed.subarray(start + 1, start + stride);
  }));
}

test('Cards GLB is aligned and deterministic, rotates XYZ properly and preserves W, UVs and winding', async () => {
  const cards = makeCardsFixture();
  const { raw, json, view } = await parseCardsGlb(exportCardsGlb(cards, cardsLook));
  assert.deepEqual(raw, Buffer.from(await exportCardsGlb(cards, cardsLook).arrayBuffer()));
  const primitive = json.meshes[0].primitives[0];
  const attrs = primitive.attributes;
  const stream = i => {
    const { bufferView, componentType } = json.accessors[i];
    const bytes = view(bufferView);
    return Array.from({ length: bytes.length / 4 }, (_, k) => componentType === 5126
      ? bytes.readFloatLE(k * 4) : bytes.readUInt32LE(k * 4));
  };
  assert.deepEqual(stream(attrs.POSITION), [0, 1, -2, 1, 1, -2, 0, 4, -2]);
  assert.deepEqual(json.accessors[attrs.POSITION].min, [0, 1, -2]);
  assert.deepEqual(json.accessors[attrs.POSITION].max, [1, 4, -2]);
  assert.deepEqual(stream(attrs.NORMAL), [0, 0, 1, 0, 0, 1, 0, 0, 1]);
  assert.deepEqual(stream(attrs.TANGENT).map(x => x || 0), [0, 1, 0, -1, 0, 1, 0, -1, 0, 1, 0, -1]);
  assert.deepEqual(stream(attrs.TEXCOORD_0), [...cards.uvs]);
  assert.deepEqual(stream(attrs.COLOR_0), [...cards.colors]);
  assert.deepEqual(stream(primitive.indices), [0, 1, 2]);
  assert.equal(json.accessors[primitive.indices].componentType, 5125);
  assert.equal(json.accessors[primitive.indices].type, 'SCALAR');
  const material = json.materials[0];
  assert.equal(material.alphaMode, 'MASK');
  assert.equal(material.alphaCutoff, cardsLook.alphaCutoff);
  assert.equal(material.doubleSided, true);
  assert.equal(material.pbrMetallicRoughness.roughnessFactor, cardsLook.roughness);
  assert.equal(material.pbrMetallicRoughness.metallicFactor, 0);
  assert.equal(material.normalTexture.scale, cardsLook.normalStrength);
  assert.equal(json.images.length, 2);
  for (const [i, image] of json.images.entries()) {
    assert.equal(image.mimeType, 'image/png');
    // Compare every byte, including straight alpha, row order and normal-map green.
    assert.deepEqual(pngPixels(view(image.bufferView)), Buffer.from(cards.atlasPlanes[i].rgba8));
  }
});

test('Cards GLB exports opaque Anime and skip-atlas, and blend without a threshold', async () => {
  const cards = makeCardsFixture();
  const blend = { ...cardsLook, alphaMode: 'blend' };
  const anime = await parseCardsGlb(exportCardsGlb({ ...cards, stats: { ...cards.stats, materialMode: 1 } }, blend));
  const skipped = await parseCardsGlb(exportCardsGlb({ ...cards, atlasPlanes: [] }, cardsLook));
  const realistic = await parseCardsGlb(exportCardsGlb(cards, blend));
  const a2c = await parseCardsGlb(exportCardsGlb(cards, { ...cardsLook, alphaMode: 'a2c', alphaCutoff: 0.42 }));
  assert.equal(a2c.json.materials[0].alphaMode, 'MASK');
  assert.equal(a2c.json.materials[0].alphaCutoff, 0.42);
  assert.equal(anime.json.materials[0].alphaMode, 'OPAQUE');
  assert.equal(skipped.json.materials[0].alphaMode, 'OPAQUE');
  assert.equal(skipped.json.images, undefined);
  assert.equal(skipped.json.materials[0].normalTexture, undefined);
  assert.equal(realistic.json.materials[0].alphaMode, 'BLEND');
  assert.equal(realistic.json.materials[0].alphaCutoff, undefined);
});

test('standalone atlas PNG keeps V=0 first across zlib stored-block boundaries', async () => {
  const width = 257, height = 130;
  const plane = { semantic: 0x203, width, height, rowOrder: 0,
    rgba8: Uint8Array.from({ length: width * height * 4 }, (_, i) => (i ^ i >>> 8) & 255) };
  const png = exportCardsAtlasPng(plane);
  assert.equal(png.type, 'image/png');
  assert.deepEqual(pngPixels(Buffer.from(await png.arrayBuffer())), Buffer.from(plane.rgba8));
  assert.throws(() => encodeCardsAtlasPng({ ...plane, rowOrder: 1 }), /V0-first/);
});

// Node knows neither Vite's ?raw loader nor extensionless TS imports. Keep
// the real shaders and production code, substituting just module resolution.
async function rendererModule() {
  const hooks = registerHooks({
    resolve(specifier, context, next) {
      if (specifier === './i18n') return next('./i18n.ts', context);
      if (specifier.endsWith('.wgsl?raw')) {
        const src = readFileSync(new URL(specifier.split('?')[0], context.parentURL), 'utf8');
        const code = `export default ${JSON.stringify(src)}`;
        return { shortCircuit: true, url: `data:text/javascript,${encodeURIComponent(code)}` };
      }
      return next(specifier, context);
    },
  });
  try { return await import('../src/webgpuRenderer.ts'); } finally { hooks.deregister(); }
}

test('Cards mip chain preserves reference coverage, linear tint, flow wrap and original PNG bytes', async () => {
  const { cardsMipLevels } = await rendererModule();
  // Sixteen texels, four covered. A naive box filter loses all four.
  const pixels = new Uint8Array(64);
  for (let i = 0; i < 16; i++) pixels.set([0, 255, 0, 0], 4 * i);
  pixels.set([255, 0, 0, 120], 0);
  pixels.set([0, 0, 255, 120], 4);
  pixels.set([255, 0, 0, 120], 8);
  pixels.set([0, 0, 255, 120], 32);
  const before = pixels.slice();
  const chain = [...cardsMipLevels(0x201, pixels, 4, 4)];
  assert.deepEqual(chain.map(l => [l.width, l.height]), [[4, 4], [2, 2], [1, 1]]);
  assert.deepEqual(pixels, before);
  const mip = chain[1].pixels;
  assert.equal(mip.filter((a, i) => i % 4 === 3 && a >= 0.35 * 255).length, 1);
  assert.deepEqual([...mip.slice(0, 3)], [188, 0, 188]); // no transparent green or gamma-space darkening
  assert.equal(chain[2].pixels[3], 30); // previous level's boost is not re-filtered
  const nf = new Uint8Array([255, 128, 128, 253, 128, 255, 128, 2]);
  const level = [...cardsMipLevels(0x202, nf, 1, 2)][1].pixels;
  assert.ok(Math.abs(Math.hypot(...Array.from(level.slice(0, 3), c => c / 127.5 - 1)) - 1) < 0.01);
  assert.ok(level[3] <= 1 || level[3] >= 254, 'mean angle must cross the 0/2π seam');
  assert.equal([...cardsMipLevels(0x202, level, 1, 1)].length, 1);
});

test('synthesized scalp is a closed, outward-facing 95% ellipsoid with analytic normals', async () => {
  const { fittedScalp } = await rendererModule();
  const headCenter = [9, -2, 5], headRadii = [2, 4, 3];
  const { positions, normals, indices } = fittedScalp({ headCenter, headRadii });
  for (let i = 0; i < positions.length; i += 3) {
    const radius = headCenter.map((c, k) => (positions[i + k] - c) / headRadii[k]);
    assert.ok(Math.abs(Math.hypot(...radius) - 0.95) < 1e-6);
    assert.ok(Math.abs(Math.hypot(...normals.subarray(i, i + 3)) - 1) < 1e-6);
  }
  const edges = new Map();
  const point = i => new Vector3().fromArray(positions, 3 * i);
  for (let i = 0; i < indices.length; i += 3) {
    const [a, b, c] = indices.subarray(i, i + 3);
    const cross = point(b).sub(point(a)).cross(point(c).sub(point(a)));
    assert.ok(cross.dot(new Vector3().fromArray(normals, 3 * a)) > 0);
    for (const [u, v] of [[a, b], [b, c], [c, a]]) {
      const key = `${Math.min(u, v)}:${Math.max(u, v)}`;
      edges.set(key, (edges.get(key) ?? 0) + 1);
    }
  }
  assert.ok([...edges.values()].every(n => n === 2));
});

// Use the renderer's real pipeline setup and the installed solver. Only the WebGPU device and DOM are fake.
async function motionPreview(t) {
  const { WebGPUGroomRenderer } = await rendererModule();
  const globals = {
    window: new EventTarget(), document: new EventTarget(),
    GPUShaderStage: { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 }, GPUColorWrite: { ALL: 15 },
    GPUBufferUsage: { COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128 },
    GPUTextureUsage: { COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 },
  };
  for (const [key, value] of Object.entries(globals)) {
    const old = Object.getOwnPropertyDescriptor(globalThis, key);
    t.after(() => { if (old) Object.defineProperty(globalThis, key, old); else delete globalThis[key]; });
    globalThis[key] = value;
  }
  const commands = [], resources = [], scopes = [], solverGroups = [];
  const resource = desc => {
    const r = { ...desc, destroyed: 0, destroy() { this.destroyed++; } };
    resources.push(r);
    return r;
  };
  const pipeline = ({ layout, compute }) => ({ name: compute?.entryPoint, getBindGroupLayout: i => layout.bindGroupLayouts[i] });
  const names = { xpbd_step: 'step', build_guide_pose: 'pose' };
  let solverLayout;
  const device = {
    limits: { maxComputeWorkgroupSizeX: 256, maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupStorageSize: 16384, maxStorageBuffersPerShaderStage: 8, maxUniformBufferBindingSize: 65536,
      maxBufferSize: 2 ** 28, maxStorageBufferBindingSize: 2 ** 27, maxComputeWorkgroupsPerDimension: 65535 },
    createShaderModule: desc => ({ ...desc, getCompilationInfo: async () => ({ messages: [] }) }),
    createBindGroupLayout: desc => desc, createPipelineLayout: desc => desc, createSampler: () => ({}),
    createRenderPipeline: pipeline, createComputePipeline: pipeline,
    async createComputePipelineAsync(desc) {
      const p = pipeline(desc);
      assert.ok(names[p.name] && desc.compute.module.code.includes('fn ' + p.name));
      solverLayout = p.getBindGroupLayout(0);
      return p;
    },
    pushErrorScope: filter => scopes.push(filter),
    popErrorScope: async () => scopes.pop() === device.errorScope ? { message: 'allocation error' } : null,
    createBuffer: desc => resource({ ...desc, getMappedRange() { return this.data = new ArrayBuffer(this.size); }, unmap() {} }),
    createTexture: desc => resource({ ...desc, createView: () => ({}) }),
    createBindGroup(desc) {
      if (desc.layout === solverLayout) solverGroups.push(desc);
      if (desc.layout === device.failLayout) throw new Error('bind group failed');
      return desc;
    },
    createCommandEncoder: () => ({
      beginComputePass() {
        let pipeline;
        return {
          setPipeline(p) { pipeline = p; commands.push(names[p.name] ?? p.name); },
          setBindGroup(i, group) {
            assert.equal(group.layout, pipeline.getBindGroupLayout(i));
            if (names[pipeline.name]) {
              const active = renderer.groomGpu ?? renderer.cardsGpu;
              assert.equal(group.entries[3].resource.buffer, active.rig.poseBuffer);
            }
          },
          dispatchWorkgroups: n => commands.push(n), end() {},
        };
      },
      beginRenderPass({ colorAttachments }) {
        commands.push(colorAttachments.length ? 'render' : 'shadow');
        return { setPipeline() {}, setVertexBuffer() {}, setIndexBuffer() {}, setBindGroup() {},
          setBlendConstant() {}, drawIndexed() {}, draw() {}, end() {} };
      },
      finish: () => 'submit',
    }),
    queue: {
      submit([x]) { assert.equal(scopes.length, 0); commands.push(x); },
      writeBuffer(buffer, offset, data) { assert.equal(offset, 0); buffer.data = data.slice(0); },
      writeTexture() {},
    },
  };
  const renderer = new WebGPUGroomRenderer(Object.assign(new EventTarget(), { clientWidth: 512, clientHeight: 512 }));
  renderer.setPaused(true); // drive frames manually
  renderer.device = device;
  await renderer.createPipelines();
  resources.length = 0; // track only per-preview allocations
  renderer.updateXpbd({ enabled: true, inertia: 1, damping: 0.12, stiffness: 0.5, wind: 1 });
  const draw = (ms, skipAnim = false) => {
    commands.length = 0;
    renderer.renderSceneAtCurrentCamera(ms, skipAnim, { width: 512, height: 512, msaaView: {}, depthView: {}, resolveView: {} });
    return commands.splice(0);
  };
  return { renderer, device, draw, commands, resources, solverGroups, scopes };
}

function motionData() {
  const xpbdGuides = new Float32Array(33 * 16 * 8);
  for (let i = 0; i < 33 * 16; ++i) {
    const k = i % 16;
    xpbdGuides.set([Math.floor(i / 16), 0, -k, k ? 1 : 0, k < 15 ? 1 : 0, k, k ? 0 : 1, 0], i * 8);
  }
  const packed = { xpbdGuideCount: 33, xpbdGuides, xpbdSkinBinds: new Float32Array(123 * 8) };
  const mesh = makeCardsFixture();
  const cards = { ...mesh, ...packed, stats: { ...mesh.stats, vertexCount: 123 }, frame: { frontAxis: 4 }, groomMmWorld: 0.1,
    collider: { headCenter: [10, 20, 30], skullRadius: 3, headRadii: [2, 3, 4], neckCenterXY: [9, 21],
      neckZBottom: 23, neckZTop: 28, neckBottomRadiiXY: [1, 2], neckTopRadiiXY: [2, 3] } };
  for (const key of ['positions', 'normals', 'tangents', 'uvs', 'colors']) {
    cards[key] = new Float32Array(mesh[key].length * 41);
    cards[key].set(mesh[key]);
  }
  const groom = { facial: false, frontAxis: 4, headCenter: [10, 20, 30], headRadius: 3, stats: { groom_mm_world: 0.1 },
    referenceColor: [0.2, 0.2, 0.2], tipRadiusWorld: 0.01, scalpPositions: mesh.positions, scalpVertexCount: 3,
    scalpIndices: new Int32Array(mesh.indices), scalpTriangleCount: 1,
    gpu: { ...packed, pointCount: 123, curveCount: 1, stripIndexCount: 4, stripIndices: new Uint32Array([0, 1, 2, 3]),
      parentPts: new Float32Array(123 * 16), shadePts: new Float32Array(123 * 12), links: new Uint32Array(123 * 4),
      curvesMeta: new Float32Array([0, 0, 0, 123]), guideLines: new Float32Array(), densityIndexCounts: new Uint32Array(101).fill(4) } };
  return { cards, groom };
}

test('Cards XPBD shares the solver ABI, resets pose before draw and clears fitted data for strands', async t => {
  const { renderer, draw, commands, resources, solverGroups } = await motionPreview(t);
  const { cards, groom } = motionData();
  assert.equal(await renderer.setCards(cards), true);
  const gpu = renderer.cardsGpu;
  const bindings = solverGroups[0];
  assert.deepEqual(bindings.layout.entries.map(e => [e.binding, e.buffer.type]),
    [[0, 'uniform'], [1, 'read-only-storage'], [2, 'storage'], [3, 'storage']]);
  const [ubo, rest, state, pose] = resources.filter(r => r.usage & (GPUBufferUsage.UNIFORM | GPUBufferUsage.STORAGE));
  assert.deepEqual(bindings.entries.map(e => [e.binding, e.resource.buffer]), [[0, ubo], [1, rest], [2, state], [3, pose]]);
  assert.equal(ubo.size, 192);
  assert.equal(rest.size, 33 * 16 * 32);
  assert.equal(state.size, rest.size);
  assert.deepEqual(new Float32Array(rest.data), cards.xpbdGuides);
  assert.equal(pose, gpu.rig.poseBuffer);
  assert.equal(pose.size, 33 * 17 * 32);
  assert.equal(gpu.skinBindBuf.size, 123 * 32);
  assert.equal(gpu.bindGroup.entries[3].resource.buffer, gpu.skinBindBuf);
  assert.equal(gpu.bindGroup.entries[4].resource.buffer, pose);
  assert.deepEqual(commands, ['step', 2, 'pose', 2, 'submit']);
  assert.deepEqual([...new Float32Array(ubo.data).slice(36)], [2, 3, 4, 1, -1, 1, -7, -2, 1, 2, 2, 3]);
  assert.deepEqual(draw(100), ['step', 2, 'pose', 2, 'shadow', 'render', 'submit']);
  assert.deepEqual(draw(110, true), ['render', 'submit']);

  const cardResources = resources.slice();
  assert.equal(await renderer.setGroom(groom, () => true), true);
  assert.ok(cardResources.every(r => r.destroyed === 1));
  const strands = renderer.groomGpu;
  const strandUbo = solverGroups[1].entries[0].resource.buffer;
  assert.notEqual(strandUbo, ubo);
  assert.ok(new Float32Array(strandUbo.data).slice(36).every(x => x === 0));
  assert.equal(strands.evalBindGroup.entries[7].resource.buffer, strands.skinBindBuf);
  assert.equal(strands.evalBindGroup.entries[8].resource.buffer, strands.rig.poseBuffer);
  assert.deepEqual(commands, ['step', 2, 'prepare_parent', 1, 'blur_pass', 1, 'blur_pass', 1, 'eval_children', 1, 'submit']);
  const finishReady = () => new Float32Array(renderer.finishUniformBuf0.data)[9];
  assert.equal(finishReady(), 0);
  assert.deepEqual(draw(200).filter(x => typeof x === 'string'), ['step', 'pose', 'eval_children', 'shadow',
    'clear_voxels', 'splat_strands', 'blur_x', 'blur_y', 'blur_z', 'bake_ao', 'render', 'submit']);
  assert.equal(finishReady(), 1);
  assert.equal(new Uint32Array(strandUbo.data)[1], 12);
  assert.ok(new Float32Array(strandUbo.data).slice(36).every(x => x === 0));
  assert.deepEqual(draw(210), ['step', 2, 'pose', 2, 'eval_children', 1, 'render', 'submit']);
  renderer.resetXpbd();
  assert.equal(finishReady(), 0);

  const rigid = { ...cards, xpbdGuideCount: 0, xpbdGuides: new Float32Array(), collider: null };
  assert.equal(await renderer.setCards(rigid), true);
  assert.equal(solverGroups.at(-1).entries[1].resource.buffer.size, 32);
  assert.equal(renderer.cardsGpu.rig.poseBuffer.size, 32);
  renderer.triggerHeadShake();
  assert.deepEqual(draw(300), ['shadow', 'render', 'submit']);
  assert.ok(renderer.shakeTime > 0);

  // A rigid facial patch may face vertically and must bypass both guide animation and strand AO.
  const facial = { ...groom, facial: true, frontAxis: 5, frameScale: 0.1,
    gpu: { ...groom.gpu, xpbdGuideCount: 0, xpbdGuides: new Float32Array() } };
  assert.equal(await renderer.setGroom(facial, () => true), true);
  assert.deepEqual(commands, ['eval_facial', 1, 'submit']);
  renderer.triggerHeadShake();
  assert.deepEqual(draw(400), ['shadow', 'render', 'submit']);
  renderer.clearGroom();
  assert.equal(await renderer.setCards(rigid), true);
  renderer.dispose();
  renderer.dispose();
  assert.ok(resources.every(r => r.destroyed === 1));
});

test('XPBD preview rollback retires only staged resources on failure, stale results and disposal', async t => {
  const { renderer, device, resources, scopes, draw } = await motionPreview(t);
  const { cards, groom } = motionData();
  await renderer.setCards(cards);
  const active = renderer.cardsGpu;
  const original = resources.splice(0);
  device.failLayout = renderer.cardsBgl; // throw after the rig and skin buffer have both been created
  await assert.rejects(renderer.setCards(cards), /bind group failed/);
  device.failLayout = null;
  device.errorScope = 'out-of-memory';
  await assert.rejects(renderer.setCards(cards), /WebGPU Cards allocation failed: allocation error/);
  await assert.rejects(renderer.setGroom(groom, () => true), /WebGPU preview allocation failed: allocation error/);
  device.errorScope = null;
  assert.equal(await renderer.setCards(cards, () => false), false);
  assert.equal(await renderer.setGroom(groom, () => false), false);
  assert.equal(renderer.cardsGpu, active);
  assert.ok(original.every(r => !r.destroyed));
  assert.deepEqual(draw(100), ['step', 2, 'pose', 2, 'shadow', 'render', 'submit']);
  assert.ok(resources.every(r => r.destroyed === 1));
  const pending = renderer.setGroom(groom, () => true);
  assert.deepEqual(scopes, []);
  renderer.dispose();
  assert.equal(await pending, false);
  assert.ok([...original, ...resources].every(r => r.destroyed === 1));
});

test('multi-node GLB retains independently selectable hair and collision spans after rotation', async () => {
  const fixture = { ...makeCardsFixture(), atlasPlanes: [] };
  const { json, raw } = await parseCardsGlb(exportCardsGlb(fixture, cardsLook));
  json.nodes.push({ name: 'Head', mesh: 0, translation: [3, 0, 0] });
  json.scenes[0].nodes.push(1);
  const body = Buffer.from(JSON.stringify(json));
  const header = Buffer.from(raw.subarray(0, 20));
  const bin = raw.subarray(20 + raw.readUInt32LE(12));
  const pad = Buffer.alloc((4 - body.length % 4) % 4, 32);
  const size = 20 + body.length + pad.length + bin.length;
  header.writeUInt32LE(size, 8);
  header.writeUInt32LE(body.length + pad.length, 12);
  const bytes = Uint8Array.from(Buffer.concat([header, body, pad, bin]));
  const asset = await loadMeshFromArrayBuffer(bytes.buffer, 'assembly.glb', false);
  for (const model of [asset, rotateMeshUpAxis(asset)]) {
    assert.equal(model.parts.length, 2);
    const hair = selectMeshPart(model, 0), head = selectMeshPart(model, 1);
    assert.equal(head.positions[0] - hair.positions[0], 3);
    assert.deepEqual([...hair.indices], [0, 1, 2]);
    assert.deepEqual(prepareColliders(model, [1], null).positions, head.positions);
    assert.deepEqual(prepareColliders(model, [1], null).indices, head.indices);
    assert.deepEqual(prepareMeshForSolver(hair).triangleUv, hair.triangleUv);
  }
});

test('Cards Bento keeps one set of shared shader and motion controls, with finish and export separated', () => {
  const html = readFileSync(new URL('../index.html', import.meta.url), 'utf8');
  const sections = new Map(Array.from(html.matchAll(/<section [^>]*data-module="([^"]+)"[^>]*>([\s\S]*?)<\/section>/g),
    ([, name, contents]) => [name, contents]));
  for (const [name, ids] of Object.entries({
    solver: ['sel-groom-mode', 'sel-cards-atlas', 'inp-cards-budget', 'btn-solve'],
    finish: ['cards-look', 'sel-cards-alpha', 'inp-cards-cutoff', 'inp-cards-normal'],
    shader: ['sel-shader', 'chk-show-hair', 'chk-show-scalp', 'inp-light', 'inp-roughness', 'inp-shadow'],
    xpbd: ['chk-xpbd', 'btn-head-shake', 'btn-xpbd-reset', 'inp-inertia', 'inp-stiffness', 'inp-damping', 'inp-wind'],
    export: ['btn-export-cards-glb', 'sel-export-cards-plane', 'btn-export-cards-atlas', 'btn-export-abc', 'btn-export-xgen-guides'],
  })) {
    for (const id of ids) {
      assert.ok(sections.get(name).includes(`id="${id}"`), `${id} belongs in ${name}`);
      assert.equal(html.split(`id="${id}"`).length, 2, `${id} must be unique`);
    }
  }
  assert.doesNotMatch(html, /id="(?:chk-show-cards|inp-cards-roughness|sel-cards-style|cards-opaque)"/);
  assert.match(sections.get('finish'), /<option value="a2c"[^>]*selected/);
  for (const name of ['finish', 'shader', 'export']) {
    assert.match(sections.get(name), /\bcards-only\b/);
    assert.match(sections.get(name), /\bstrands-only\b/);
  }
});

test('XGen scale controls share the strands-only export Bento and both Maya downloads', () => {
  const html = readFileSync(new URL('../index.html', import.meta.url), 'utf8');
  const main = readFileSync(new URL('../src/main.ts', import.meta.url), 'utf8');
  const panel = html.match(/data-module="export"[^>]*>([\s\S]*?)<\/section>/)[1];
  const tile = panel.split('<div class="bento-tile span-2 strands-only">')
    .find(part => part.includes('data-i18n="export.xgenLabel"')).split('<div class="bento-tile')[0];
  for (const id of ['sel-xgen-scale-mode', 'inp-xgen-scale-cm', 'xgen-scale-preview',
                    'btn-export-xgen-guides', 'btn-export-xgen-interactive']) {
    assert.ok(tile.includes(`id="${id}"`));
    assert.equal(html.split(`id="${id}"`).length, 2);
    assert.ok(main.includes(`('${id}')`));
  }
  assert.deepEqual([...tile.matchAll(/<option value="([^"]+)"/g)].map(m => m[1]),
    ['SCENE_METERS_TO_CM', 'RAW_CM', 'GROOM_CALIBRATED', 'CUSTOM']);
  assert.match(tile, /value="SCENE_METERS_TO_CM"[^>]*selected/);
  assert.match(tile, /id="xgen-custom-field"[^>]*hidden/);
  assert.match(tile, /type="number"[^>]*id="inp-xgen-scale-cm"[^>]*value="100"/);
  assert.match(main, /xgenScaleMode\.addEventListener\('change', syncXgenScale\)/);
  assert.match(main, /xgenScaleCm\.addEventListener\('input', syncXgenScale\)/);
  assert.match(main, /customScaleCm: xgenScaleCm\.valueAsNumber/);
  assert.match(main, /resolveXGenScaleCm\(currentGroom, options\)/);
  for (const profile of ['XGEN_GUIDES', 'XGEN_INTERACTIVE']) {
    assert.ok(main.includes(`exportXGenBundleZip(currentGroom!, base, '${profile}', readXgenOptions())`));
  }
});

test('XGen preview, warning and validation messages cover all four languages', (t) => {
  const previous = getLang();
  t.after(() => setLang(previous));
  const scripts = { zh: /[\u4e00-\u9fff]/, en: /[a-z]/i, ja: /[\u3040-\u30ff\u4e00-\u9fff]/, ko: /[가-힣]/ };
  for (const lang of SUPPORTED_LANGS) {
    setLang(lang);
    for (const name of ['Scale', 'Scene', 'Raw', 'Calibrated', 'Custom', 'Preview', 'Warning',
                        'InvalidCustom', 'MissingCalibration']) {
      assert.match(i18nT('export.xgen' + name), scripts[lang], lang + ' ' + name);
    }
    assert.match(i18nT('export.xgenPreview'), /\{scale\}.*\{height\}/);
    assert.match(i18nT('export.xgenUnit'), /cm|厘米/);
  }
});

test('Language dropdown supports zh, en, ja, ko with full DOM and i18n coverage', (t) => {
  const html = readFileSync(new URL('../index.html', import.meta.url), 'utf8');
  assert.match(html, /id="lang-switch"/);
  assert.match(html, /id="lang-trigger"[^>]*aria-haspopup="menu"/);
  assert.match(html, /id="lang-menu"[^>]*role="menu"/);
  assert.deepEqual([...SUPPORTED_LANGS], ['zh', 'en', 'ja', 'ko']);
  for (const code of SUPPORTED_LANGS) {
    assert.match(html, new RegExp(`data-lang-btn="${code}"`), `missing button for ${code}`);
  }
  const prev = getLang();
  t.after(() => setLang(prev));
  const i18nKeys = Array.from(new Set(Array.from(html.matchAll(/data-i18n(?:-(?:title|aria))?="([^"]+)"/g), ([, key]) => key)));
  assert.ok(i18nKeys.length > 50, 'expected HTML i18n keys');
  for (const code of SUPPORTED_LANGS) {
    setLang(code);
    assert.equal(getLang(), code);
    for (const key of i18nKeys) {
      const text = i18nT(key);
      assert.equal(typeof text, 'string', `${code}.${key} must be a string`);
      assert.ok(text.trim().length > 0, `${code}.${key} must be non-empty`);
    }
  }
  setLang('ja');
  assert.match(i18nT('mode.tabHead'), /頭髪/);
  assert.match(i18nT('cards.trigger'), /ヘアカード/);
  assert.match(formatAppError('solve', 'out of memory'), /メモリ/);
  setLang('ko');
  assert.match(i18nT('mode.tabHead'), /헤어/);
  assert.match(i18nT('cards.trigger'), /헤어 카드/);
  assert.match(formatAppError('solve', 'out of memory'), /메모리/);
});

test('refitCardsMotionToMacroGuides clusters layered card guides and binds lining cards tightly', () => {
  // Build 2 overlapping layered cards (long + upper shingle) + 1 unbound lining card nearby.
  const positions = [];
  const indices = [];
  const binds = [];
  const makeCard = (xOff, zStart, zEnd, origGuide, bound) => {
    const baseV = positions.length / 3;
    const rows = 8;
    for (let r = 0; r < rows; r++) {
      const t = r / (rows - 1);
      const z = zStart + (zEnd - zStart) * t;
      const y = -0.02 * Math.sin(t * Math.PI);
      positions.push(xOff - 0.008, y, z, xOff + 0.008, y, z);
      const knot = 1 + t * 14;
      for (let c = 0; c < 2; c++) {
        if (bound) binds.push(origGuide, knot, r === 0 ? 1 : 0, 1, c ? 0.008 : -0.008, 0, 0, 0);
        else binds.push(-1, 0, 1, 0, 0, 0, 0, 0);
      }
      if (r > 0) {
        const a = baseV + (r - 1) * 2, b = a + 1, c0 = baseV + r * 2, d = c0 + 1;
        indices.push(a, c0, b, b, c0, d);
      }
    }
  };
  makeCard(0.0, 0.1, -0.3, 0, true);     // long outer card
  makeCard(0.004, 0.1, -0.1, 1, true);   // overlapping upper shingle
  makeCard(-0.004, 0.1, -0.25, -1, false); // previously unbound lining card
  const xpbdGuides = new Float32Array(2 * 16 * 8);
  for (let g = 0; g < 2; g++) {
    const zEnd = g === 0 ? -0.3 : -0.1;
    for (let k = 0; k < 16; k++) {
      const t = k / 15;
      const z = 0.1 + (zEnd - 0.1) * t;
      xpbdGuides.set([g * 0.004, 0, z, k <= 1 ? 0 : 1000, k < 15 ? 0.025 : 0, Math.max(0, k - 1) * 0.025, k <= 1 ? 1 : 0.01, 0], (g * 16 + k) * 8);
    }
  }
  const vCount = positions.length / 3;
  const raw = {
    positions: new Float32Array(positions),
    normals: new Float32Array(vCount * 3),
    tangents: new Float32Array(vCount * 4),
    uvs: new Float32Array(vCount * 2),
    colors: new Float32Array(vCount * 4),
    indices: new Uint32Array(indices),
    atlasPlanes: [],
    frame: { origin: [0, 0, 0], scale: 1, frontAxis: 3 },
    metersPerWorldUnit: 1,
    groomMmWorld: 0.001,
    xpbdGuideCount: 2,
    xpbdGuides,
    xpbdSkinBinds: new Float32Array(binds),
    collider: { headCenter: [0, 0, 0.05], skullRadius: 0.095, headRadii: [0.09, 0.09, 0.1],
      neckCenterXY: [0, 0], neckZBottom: -0.15, neckZTop: -0.05, neckBottomRadiiXY: [0.05, 0.05], neckTopRadiiXY: [0.05, 0.05] },
    stats: { vertexCount: vCount, indexCount: indices.length, cardCount: 3, tileCount: 1, outputFlags: 0,
      styleMode: 2, materialMode: 2, triangleBudget: 5000, stage02Ms: 1, backendMs: 1, atlasMs: 1, wasmMode: 'wasm64' },
  };
  const refit = refitCardsMotionToMacroGuides(raw);
  assert.equal(refit.xpbdGuideCount, 1, 'overlapping layered cards should share one cohesive macro guide');
  assert.equal(refit.xpbdGuides.length, 16 * 8);
  assert.equal(refit.xpbdSkinBinds.length, vCount * 8);
  let boundCount = 0;
  let maxOff = 0;
  for (let i = 0; i < vCount; i++) {
    const o = i * 8;
    assert.equal(refit.xpbdSkinBinds[o], 0);
    if (refit.xpbdSkinBinds[o + 3] > 0.5) boundCount++;
    const d = Math.hypot(refit.xpbdSkinBinds[o + 4], refit.xpbdSkinBinds[o + 5], refit.xpbdSkinBinds[o + 6]);
    if (d > maxOff) maxOff = d;
  }
  assert.equal(boundCount, vCount, 'lining card vertices must be bound to the macro guide');
  assert.ok(maxOff < 0.025, `expected tight card-to-guide offset (<25mm), got ${(maxOff * 1000).toFixed(1)}mm`);
});

// Three rails packed column-first. The slanted cross-section and returning
// tip make closest-point projection disagree both within and between rows.
function foldedCards(origins, scale = 1) {
  const centers = [[0, 0], [0.004, -0.012], [0.032, -0.08], [0.058, -0.09], [0.022, -0.03]];
  const positions = [], indices = [], binds = [], uvs = [];
  const guides = new Float32Array(origins.length * 128);
  for (const [g, x] of origins.entries()) {
    const base = positions.length / 3;
    for (let k = 0; k < 16; k++) {
      guides.set([x * scale, 0, (1 - k) * scale * .01, k > 1 ? 100 : 0, k < 15 ? .01 * scale : 0,
        Math.max(0, k - 1) * scale * .01, k <= 1 ? 1 : .01, 0], g * 128 + k * 8);
    }
    for (let col = 0; col < 3; col++) {
      for (const [r, [y, z]] of centers.entries()) {
        const side = col - 1;
        positions.push((x + side * .012) * scale, (y + side * .006) * scale, (z + side * .008) * scale);
        binds.push(g, 1 + r * 3.5, [1, .5, 0, 0, 0][r], 1, 0, 0, 0, 0);
        uvs.push(col / 2, r / 4);
        if (col && r) {
          const i = base + col * 5 + r;
          indices.push(i - 6, i - 1, i, i - 6, i, i - 5);
        }
      }
    }
  }
  const vertexCount = positions.length / 3;
  return { ...makeCardsFixture(), positions: new Float32Array(positions), indices: new Uint32Array(indices),
    normals: new Float32Array(3 * vertexCount), tangents: new Float32Array(4 * vertexCount),
    colors: new Float32Array(4 * vertexCount), uvs: new Float32Array(uvs),
    stats: { vertexCount, styleMode: 2, materialMode: 2 }, frame: { frontAxis: 4, origin: [0, 0, 0] },
    groomMmWorld: scale * .001, metersPerWorldUnit: 1 / scale, collider: null,
    xpbdGuideCount: origins.length, xpbdGuides: guides, xpbdSkinBinds: new Float32Array(binds) };
}

test('folded card rows retain a single monotone address, authored hold and exact rest offsets at any scale', () => {
  for (const scale of [1, 100]) {
    const raw = foldedCards([0, .004], scale);
    const original = raw.xpbdSkinBinds.slice();
    const { xpbdGuideCount, xpbdGuides: g, xpbdSkinBinds: b } = refitCardsMotionToMacroGuides(raw);
    assert.equal(xpbdGuideCount, 1);
    assert.deepEqual(raw.xpbdSkinBinds, original);
    for (const first of [0, 15]) {
      let previous = -1;
      for (let row = 0; row < 5; ++row) {
        const k = b[8 * (first + row) + 1];
        assert.ok(k > previous);
        previous = k;
        const lo = Math.min(14, Math.floor(k));
        const center = new Vector3().fromArray(g, 8 * lo).lerp(new Vector3().fromArray(g, 8 * (lo + 1)), k - lo);
        for (const col of [0, 5, 10]) {
          const v = first + row + col;
          assert.deepEqual([...b.slice(8 * v, 8 * v + 4)], [0, k, original[8 * v + 2], 1]);
          const rest = new Vector3().fromArray(b, 8 * v + 4).add(center);
          assert.ok(rest.distanceTo(new Vector3().fromArray(raw.positions, 3 * v)) < scale * 1e-7);
        }
      }
      assert.equal(b[first * 8 + 1], 1);
      assert.equal(previous, 15);
    }
  }
});

test('lining uses shared UV rows, leaves remote patches rigid, and never enters another lock’s triangle range', () => {
  const raw = foldedCards([0, .004, .3]);
  for (let i = 15; i < 45; i++) raw.xpbdSkinBinds.set([0, 0, 1, 0], i * 8);
  const cards = refitCardsMotionToMacroGuides(raw);
  const b = cards.xpbdSkinBinds;
  for (let i = 15; i < 30; ++i) {
    assert.deepEqual([...b.slice(8 * i, 8 * i + 4)], [0, b[8 * (i % 5) + 1], Number(i % 5 === 0), 1]);
    assert.deepEqual([...b.slice(8 * (i + 15), 8 * (i + 15) + 4)], [-1, 0, 1, 0]);
  }
  assert.deepEqual([...cardTriangleRanges(cards)], [2, 98, ...raw.indices.slice(0, 96)]);
});

test('independent guides survive the old 128 cap and only exchange reciprocal free stations inside a workgroup', () => {
  const raw = foldedCards(Array.from({ length: 130 }, (_, i) => .025 * i));
  const { xpbdGuides: g, xpbdGuideCount, xpbdSkinBinds: b } = refitCardsMotionToMacroGuides(raw);
  assert.equal(xpbdGuideCount, 130);
  const groups = new Set();
  for (let i = 0; i < g.length / 8; ++i) {
    const mate = g[8 * i + 7] - 1;
    if (mate < 0) continue;
    assert.ok(g[8 * i + 3] > 0 && g[8 * mate + 3] > 0);
    assert.equal(g[mate * 8 + 7], i + 1);
    assert.notEqual(i >> 4, mate >> 4);
    assert.equal(i >> 9, mate >> 9);
    groups.add(i >> 9);
  }
  assert.equal(groups.size, 5);
  assert.equal(new Set(Array.from({ length: 130 }, (_, i) => b[15 * i * 8])).size, 130);
});

// Column-first strips with slanted rows. Each strip starts with a native
// hard pin, including shingles whose apparent root is halfway down a plait.
function gatheredCards(paths, scale = 1, frontAxis = 1) {
  const cards = foldedCards(paths.map(() => 0), scale);
  const radius = .095 * scale;
  const headCenter = [.3 * scale, -.2 * scale, .1 * scale];
  cards.collider = { skullRadius: radius, headCenter };
  cards.frame.frontAxis = frontAxis;
  for (const [i, path] of paths.entries()) {
    const position = (t, rail = 0) => {
      const [x, y, z] = path(t);
      const local = frontAxis === 4 ? [y, -x, z] : [x, y, z];
      return local.map((value, a) => headCenter[a] + radius * (value + rail * [.05, .02, .03][a]));
    };
    const pin = i % 2 ? 9 : 2;
    for (let k = 0; k < 16; k++) {
      cards.xpbdGuides.set([...position((k - pin) / (15 - pin)), k <= pin ? 0 : 100], (i * 16 + k) * 8);
    }
    for (let v = 0; v < 15; ++v) {
      const t = (v % 5) / 4;
      cards.positions.set(position(t, Math.floor(v / 5) - 1), (i * 15 + v) * 3);
      cards.xpbdSkinBinds[(i * 15 + v) * 8 + 1] = pin + (15 - pin) * t;
    }
  }
  return cards;
}

test('overlapping plait lobes follow one collar by height and leave the incoming bun fixed', () => {
  const paths = Array.from({ length: 9 }, (_, i) =>
    t => [-1.2, .95 + .09 * Math.cos(Math.PI * (i + t)), .3 - .4 * i - .8 * t]);
  paths.push(t => [-1, .8, .4 + .6 * t]); // incoming bun
  paths.push(t => [.9, .8, .6 - 1.5 * t]); // loose temple curl
  for (const [scale, front] of [[1, 1], [100, 4]]) {
    const raw = gatheredCards(paths, scale, front);
    const original = raw.xpbdSkinBinds.slice();
    const cards = refitCardsMotionToMacroGuides(raw);
    const { xpbdSkinBinds: b, xpbdGuides: g } = cards;
    const rope = b[0];
    assert.deepEqual(raw.xpbdSkinBinds, original);
    assert.equal(cards.xpbdGuideCount, 2);
    assert.equal(b[9 * 120], -1);
    assert.notEqual(b[10 * 120], rope);
    assert.equal(b[10 * 120 + 2], 1);
    for (let k = 0; k < 16; ++k) {
      const o = (rope * 16 + k) * 8;
      assert.equal(g[o + 3] === 0, k === 0);
      assert.equal(g[o + 7], 0, 'no cohesion mates outside the plait');
      if (k) assert.ok(g[o + 2] < g[o - 6]);
    }
    assert.ok(g[rope * 128 + 126] < .001, 'the tassel uses long-strand restoration');
    for (let i = 0; i < 9; ++i) {
      const start = i * 120;
      assert.equal(original[start + 2], 1);
      assert.equal(b[start + 2] === 1, i === 0, 'no hard pin at a shingle start');
      if (i) {
        const overlap = start - 120 + 2 * 8;
        assert.ok(Math.abs(b[start + 1] - b[overlap + 1]) < 1e-5);
        assert.ok(Math.abs(b[start + 2] - b[overlap + 2]) < 1e-5);
      }
      for (let row = 0; row < 5; ++row) {
        const o = start + row * 8, k = b[o + 1], lo = Math.min(14, Math.floor(k));
        const j = (rope * 16 + lo) * 8;
        const rest = new Vector3().fromArray(g, j).lerp(new Vector3().fromArray(g, j + 8), k - lo);
        for (const rail of [0, 5, 10]) {
          const v = o / 8 + rail;
          assert.deepEqual([...b.slice(v * 8, v * 8 + 4)], [rope, k, b[o + 2], 2]);
          const p = new Vector3().fromArray(b, v * 8 + 4).add(rest);
          assert.ok(p.distanceTo(new Vector3().fromArray(raw.positions, v * 3)) < scale * 1e-7);
        }
      }
    }
    assert.equal(b[8 * (8 * 15 + 4) + 1], 15);
    const ranges = cardTriangleRanges(cards);
    assert.equal(ranges[rope + 1] - ranges[rope], 9 * 48);
  }
});

test('twin ties have independent ropes, downstream followers and no false bundle on a loose fan', () => {
  const paths = [-1, 1].flatMap(sign => [
    ...Array.from({ length: 7 }, (_, i) => t => [-.7 - t, sign * (1.05 + t * (1 + .14 * i)), .7 - 4.8 * t]),
    t => [-1.3, sign * (1.9 + .4 * t), -1.4 - 2.4 * t],
  ]);
  const cards = refitCardsMotionToMacroGuides(gatheredCards(paths));
  assert.equal(cards.xpbdGuideCount, 2);
  const b = cards.xpbdSkinBinds;
  assert.notEqual(b[0], b[8 * 120]);
  for (let i = 0; i < 16; ++i) {
    const o = i * 120;
    assert.equal(b[o], b[i < 8 ? 0 : 8 * 120]);
    assert.equal(b[o + 2], i % 8 === 7 ? 0 : 1);
  }
  const fan = Array.from({ length: 16 }, (_, i) => t =>
    [-.3 - .1 * i - .4 * t, .85 + .08 * i + .5 * t, .4 - .09 * i - 3 * t]);
  const loose = refitCardsMotionToMacroGuides(gatheredCards(fan));
  for (let i = 0; i < fan.length; ++i) {
    assert.deepEqual([...loose.xpbdSkinBinds.slice(i * 120 + 2, i * 120 + 4)], [1, 1]);
  }
});

test('Cards limits the live pose once before both passes and applies exactly the solver head transform', async t => {
  const { renderer, resources, solverGroups, draw } = await motionPreview(t);
  const cards = refitCardsMotionToMacroGuides(foldedCards([0, .004, .06], 100));
  assert.equal(await renderer.setCards(cards), true);
  const gpu = renderer.cardsGpu;
  assert.deepEqual(new Float32Array(solverGroups[0].entries[1].resource.buffer.data), cards.xpbdGuides);
  assert.deepEqual(gpu.limiter.group.entries.map(e => e.resource.buffer),
    [gpu.skinBindBuf, gpu.rig.poseBuffer, gpu.response, gpu.limiter.ranges, gpu.vertex]);
  assert.equal(gpu.bindGroup.entries[5].resource.buffer, gpu.response);
  assert.deepEqual(new Uint32Array(gpu.limiter.ranges.data), cardTriangleRanges(cards));
  assert.ok(gpu.vertex.usage & GPUBufferUsage.STORAGE);
  renderer.triggerHeadShake();
  renderer.shakeTime = 1.75;
  assert.deepEqual(draw(100), ['step', 1, 'pose', 1, 'limit_cards', 2, 'shadow', 'render', 'submit']);
  const uniform = new Float32Array(solverGroups[0].entries[0].resource.buffer.data);
  const head = new Matrix4().fromArray(renderer.cardsUbo, 32);
  const pivot = new Vector3().fromArray(uniform, 8);
  const q = new Quaternion().fromArray(uniform, 20);
  const move = new Vector3().fromArray(uniform, 28);
  assert.ok(Math.abs(q.w) < .999 && move.length() > 0);
  assert.equal(renderer.cardsUbo[51], 100);
  assert.equal(renderer.cardsUbo[51], uniform[15]);
  assert.equal(renderer.cardsUbo[67], 2);
  const p = new Vector3().fromArray(cards.positions, 6);
  const expected = p.clone().sub(pivot).applyQuaternion(q).add(pivot).add(move);
  assert.ok(expected.distanceTo(p.applyMatrix4(head)) < 1e-5);
  assert.deepEqual(draw(110, true), ['render', 'submit']);
  renderer.resetXpbd();
  assert.deepEqual([...renderer.headMatrixRaw], new Matrix4().elements);
  renderer.dispose();
  assert.ok(resources.every(r => r.destroyed === 1));
});

test('camera zoom bounds scale with model size instead of locking millimeter-scale OBJs at distance 50', async t => {
  const { renderer } = await motionPreview(t);
  // Reproduce archived user OBJ bounds (~500 units wide, baseCamDistance ~1244).
  renderer.frameBounds([-250.76, -210.06, -289.56], [239.90, 316.70, 246.52], 4);
  const base = renderer.baseCamDistance;
  assert.ok(base > 1000, `expected mm-scale baseCamDistance > 1000, got ${base}`);
  const zoomedIn = renderer.clampZoom(base * 0.85);
  assert.ok(Math.abs(zoomedIn - base * 0.85) < 1e-6, 'zooming in must not clamp down to 50');
  const zoomedOut = renderer.clampZoom(zoomedIn * 1.3);
  assert.ok(zoomedOut > zoomedIn, 'zooming back out must increase distance freely');
  assert.equal(renderer.clampZoom(base * 0.01), base * 0.035);
  assert.equal(renderer.clampZoom(base * 50), base * 20);
  // Also verify tiny sub-meter assets stay proportionally zoomable.
  renderer.frameBounds([-0.005, -0.005, -0.005], [0.005, 0.005, 0.005], 4);
  const tinyBase = renderer.baseCamDistance;
  assert.ok(tinyBase < 0.05);
  assert.ok(renderer.clampZoom(tinyBase * 0.5) < tinyBase, 'tiny model must be able to zoom in');
  renderer.dispose();
});

test('strand worker passes calibrated world units to both preview packing exports', async t => {
  const base = 'https://strand-wasm.invalid/';
  const hooks = registerHooks({
    resolve(url, context, next) {
      if (!url.startsWith(base)) return next(url, context);
      return { shortCircuit: true, url: 'data:text/javascript,export default () => self.wasm' };
    },
  });
  const messages = [];
  const memory = new ArrayBuffer(1024);
  const offsets = new Int32Array(memory);
  offsets.set([0, 2, 4], 1);
  const wasm = {
    HEAP32: offsets, HEAPU8: new Uint8Array(memory),
    _mtg_wasm_last_error: () => 0, _mtg_wasm_gpu_physics_layout: () => 1,
    _mtg_wasm_solve: () => 12, _mtg_wasm_destroy() {},
    _mtg_wasm_stats_json_ptr: () => 64, _mtg_wasm_frame_front_axis: () => 1,
    _mtg_wasm_curve_count: () => 2, _mtg_wasm_guide_count: () => 1, _mtg_wasm_render_count: () => 1,
    _mtg_wasm_curve_offsets: () => 4,
  };
  globalThis.self = { crossOriginIsolated: true, wasm, postMessage: m => messages.push(m) };
  t.after(() => { hooks.deregister(); delete globalThis.self; });
  t.mock.method(WebAssembly, 'Memory', function () { throw new TypeError('wasm32'); });
  await import('../src/solver.worker.ts?strand-scale');
  const request = { id: 1, wasmBaseUrl: base, mesh: { baseColorLinear: [1, 1, 1] },
    params: { strandCount: 1, tipRadiusMm: .028 } };
  for (const [frame, mm, skull, units, radius] of [
    [.25, .001, undefined, 1, .095], [.08, .1, 8, 100, 8], [250, 1, undefined, 1000, 95],
    [12, 0, undefined, 1, .095],
  ]) {
    const stats = new TextEncoder().encode(JSON.stringify({
      cranial_center_world: [0, 0, 0], groom_mm_world: mm, skull_radius_world: skull,
    }));
    wasm.HEAPU8.set(stats, 64);
    wasm._mtg_wasm_stats_json_len = () => stats.length;
    wasm._mtg_wasm_frame_scale = () => frame;
    for (const budgeted of [true, false]) {
      // Stop at the native boundary before the worker reads any output buffers.
      const pack = t.mock.fn(() => { throw new Error('preview arguments captured'); });
      wasm._mtg_wasm_pack_gpu_budgeted = budgeted ? pack : undefined;
      wasm._mtg_wasm_pack_gpu = budgeted ? undefined : pack;
      await self.onmessage({ data: request });
      assert.equal(messages.at(-1).error, 'preview arguments captured');
      const args = pack.mock.calls[0].arguments;
      assert.deepEqual(args.slice(0, 2), [12, .028]);
      assert.deepEqual(args.slice(-2), [units, radius]);
    }
  }
});

// Check the native packing contract directly, independent of any cached WASM binary.
const strandApi = readFileSync(new URL('../../native/src/wasm_api.cpp', import.meta.url), 'utf8');
const strandPack = strandApi.slice(strandApi.indexOf('uint32_t mtg_wasm_pack_gpu_budgeted('),
  strandApi.indexOf('void mtg_wasm_pack_gpu('));

test('strand tips and core visibility use the calibrated metric scale, preserving facial radii', () => {
  assert.match(strandPack, /tip_world = s->facial \? rad\[offsets\[guide_count \+ 1u\] - 1\] :\s*tip_radius_mm \* 0\.001f \* world_units_per_meter;/);
  assert.match(strandPack, /core_thresh = s->facial \? 0\.f : tip_world \* 0\.01f;/);
  assert.match(strandPack, /out\.tip_radius_world = tip_world;/);
});

test('guide overlay keeps the terminal segment across the 47, 48 and 49 control stride boundary', () => {
  const overlay = strandPack.slice(strandPack.indexOf('const uint32_t guide_step'));
  assert.match(overlay, /for \(uint32_t p = a; p \+ 1u < b; p \+= step\)/);
  assert.match(overlay, /pn = std::min\(b - 1u, p \+ step\);/);
  assert.match(overlay, /out\.guide_lines\.push_back\(pos\[3 \* pn \+ 2\]\)/);
  const divisor = Number(overlay.match(/step = std::max\(1u, \(b - a\) \/ (\d+)u\)/)?.[1]);
  for (const [controls, segments, lastSpan] of [[47, 46, 1], [48, 24, 1], [49, 24, 2]]) {
    const step = Math.max(1, Math.floor(controls / divisor));
    const count = Math.ceil((controls - 1) / step);
    assert.equal(count, segments);
    assert.equal(controls - 1 - (count - 1) * step, lastSpan);
  }
});

test('braid compaction maps every simulation slot independently of authored guide membership', () => {
  const limiter = strandApi.slice(strandApi.indexOf('limit_physics_guides('), strandApi.indexOf('static void pair_guide_stations'));
  assert.match(limiter, /old_to_new\(count, -1\)/);
  assert.match(limiter, /std::iota\(old_to_new\.begin\(\), old_to_new\.end\(\), 0\);\s*return old_to_new;/);
  assert.match(limiter, /if \(!chosen\[i\]\) continue;\s*old_to_new\[i\] = int32_t\(kept\);/);
  assert.match(limiter, /old_to_new\[nearest\[uint32_t\(slot\)\]\]/);
  const remap = strandPack.slice(strandPack.indexOf('const auto old_to_new'), strandPack.indexOf('const auto physics_bytes'));
  assert.match(remap, /for \(auto& bc : braid_clusters\)/);
  assert.doesNotMatch(remap, /guide_curves/);
  assert.match(remap, /bc\.sim_gi = slot >= 0 && uint32_t\(slot\) < old_to_new\.size\(\) \? old_to_new\[uint32_t\(slot\)\] : -1;/);
  assert.match(strandPack, /slot = braid \? braid->sim_gi :/);
  assert.match(strandPack, /sim_gi = slot >= 0 && uint32_t\(slot\) < sim_guides\.size\(\) \? slot : -1;/);
  assert.match(strandPack, /if \(sim_gi >= 0\) \{\s*const auto& guide = sim_guides\[uint32_t\(sim_gi\)\];/);
});
