/**
 * Pure TypeScript Ogawa v1 Alembic (.abc) static Unreal/Blender Groom writer,
 * ported directly from addon/any_hair/core/ue_groom_export.py.
 * Zero external SDK dependencies — exports directly in the browser.
 */
import type { GroomBuffers } from './types';

export const DATA_BIT = 1n << 63n;
export const SCALAR = 1;
export const ARRAY = 2;
export const POD_BOOL = 0;
export const POD_UINT8 = 1;
export const POD_INT16 = 4;
export const POD_UINT32 = 5;
export const POD_INT32 = 6;
export const POD_F32 = 10;
export const POD_F64 = 11;

export const CURVE_SCHEMA = 'schema=AbcGeom_Curve_v2;schemaBaseType=AbcGeom_GeomBase_v1';
export const XFORM_SCHEMA = 'schema=AbcGeom_Xform_v3';

const enc = new TextEncoder();

class ByteSink {
  private chunks: Uint8Array[] = [];
  private offset = 0;

  tell(): number {
    return this.offset;
  }

  write(bytes: Uint8Array): void {
    if (bytes.byteLength === 0) return;
    this.chunks.push(bytes);
    this.offset += bytes.byteLength;
  }

  toBlob(mime = 'application/octet-stream'): Blob {
    return new Blob(this.chunks as BlobPart[], { type: mime });
  }

  toUint8Array(): Uint8Array {
    return concatBytes(this.chunks);
  }
}

function u64LE(v: bigint): Uint8Array {
  const b = new Uint8Array(8);
  new DataView(b.buffer).setBigUint64(0, v, true);
  return b;
}

function u32LE(v: number): Uint8Array {
  const b = new Uint8Array(4);
  new DataView(b.buffer).setUint32(0, v >>> 0, true);
  return b;
}

function i32LE(v: number): Uint8Array {
  const b = new Uint8Array(4);
  new DataView(b.buffer).setInt32(0, v | 0, true);
  return b;
}

function i16LE(v: number): Uint8Array {
  const b = new Uint8Array(2);
  new DataView(b.buffer).setInt16(0, v, true);
  return b;
}

function concatBytes(parts: Uint8Array[]): Uint8Array {
  let total = 0;
  for (const p of parts) total += p.byteLength;
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.byteLength;
  }
  return out;
}

/** Deterministic 128-bit content key for Ogawa cache/dedup tags */
function contentKey(blocks: Uint8Array[]): Uint8Array {
  let h1 = 0x6c62272e07bb0142n;
  let h2 = 0x62b821756295c58dn;
  const prime = 0x00000100000001b3n;
  const mask64 = 0xffffffffffffffffn;
  for (const block of blocks) {
    const step = block.byteLength > 65536 ? 7 : 1;
    for (let i = 0; i < block.byteLength; i += step) {
      const b = BigInt(block[i]);
      h1 = ((h1 ^ b) * prime) & mask64;
      h2 = ((h2 ^ (b + BigInt(i & 255))) * prime) & mask64;
    }
    h1 = ((h1 ^ BigInt(block.byteLength)) * prime) & mask64;
  }
  const out = new Uint8Array(16);
  const dv = new DataView(out.buffer);
  dv.setBigUint64(0, h1, true);
  dv.setBigUint64(8, h2, true);
  return out;
}

export interface PropNode {
  name: string;
  flags: number;
  meta: string;
  pointer: bigint;
  key: Uint8Array;
}

function propHeader(p: PropNode): Uint8Array {
  const nameB = enc.encode(p.name);
  const metaB = enc.encode(p.meta);
  const flags = p.flags | (metaB.length ? (0xff << 20) : 0);
  const parts: Uint8Array[] = [u32LE(flags)];
  if (p.flags !== 0) parts.push(new Uint8Array([1]));
  parts.push(new Uint8Array([nameB.length]), nameB);
  if (metaB.length) parts.push(new Uint8Array([metaB.length]), metaB);
  return concatBytes(parts);
}

export class OgawaWriter {
  private sink = new ByteSink();
  private headerBytes = new Uint8Array(16);

  constructor() {
    this.headerBytes.set(enc.encode('Ogawa'), 0);
    this.headerBytes[5] = 0x00;
    this.headerBytes[6] = 0x00;
    this.headerBytes[7] = 0x01;
    this.sink.write(this.headerBytes);
  }

  data(...blocks: Uint8Array[]): bigint {
    let size = 0;
    for (const b of blocks) size += b.byteLength;
    if (size === 0) return DATA_BIT;
    const addr = BigInt(this.sink.tell());
    this.sink.write(u64LE(BigInt(size)));
    for (const b of blocks) this.sink.write(b);
    return addr | DATA_BIT;
  }

  group(entries: bigint[]): bigint {
    if (entries.length === 0) return 0n;
    const addr = BigInt(this.sink.tell());
    const buf = new Uint8Array((entries.length + 1) * 8);
    const dv = new DataView(buf.buffer);
    dv.setBigUint64(0, BigInt(entries.length), true);
    for (let i = 0; i < entries.length; i++) {
      dv.setBigUint64((i + 1) * 8, entries[i], true);
    }
    this.sink.write(buf);
    return addr;
  }

  leaf(name: string, pod: number, extent: number, raw: Uint8Array, array = false, meta = ''): PropNode {
    const key = contentKey([raw]);
    const sample = this.data(key, raw);
    const entries = array ? [sample, DATA_BIT] : [sample];
    const flags = (extent << 12) | (pod << 4) | 0x0c00 | (array ? ARRAY : SCALAR);
    return { name, flags, meta, pointer: this.group(entries), key };
  }

  compound(name: string, children: PropNode[], meta = ''): PropNode {
    const headers = concatBytes(children.map(propHeader));
    const entries = children.map((c) => c.pointer);
    if (entries.length) entries.push(this.data(headers));
    const key = contentKey([headers, ...children.map((c) => c.key)]);
    return { name, flags: 0, meta, pointer: this.group(entries), key };
  }

  object(
    name: string,
    meta: string,
    props: PropNode,
    children: Array<{ header: Uint8Array; pointer: bigint; key: Uint8Array }> = [],
  ) {
    const childHeaders = concatBytes(children.map((c) => c.header));
    const childKey = contentKey([childHeaders, ...children.map((c) => c.key)]);
    const headers = this.data(childHeaders, props.key, childKey);
    const pointer = this.group([props.pointer, ...children.map((c) => c.pointer), headers]);
    const nameB = enc.encode(name);
    const metaB = enc.encode(meta);
    const header = metaB.length
      ? concatBytes([u32LE(nameB.length), nameB, new Uint8Array([0xff]), u32LE(metaB.length), metaB])
      : concatBytes([u32LE(nameB.length), nameB, new Uint8Array([0])]);
    return { header, pointer, key: contentKey([props.key, childKey]) };
  }

  private finalizeArchive(top: bigint, archiveInfo: string): void {
    const tsBuf = new Uint8Array(24);
    const dv = new DataView(tsBuf.buffer);
    dv.setUint32(0, 1, true);
    dv.setFloat64(4, 1.0, true);
    dv.setUint32(12, 1, true);
    dv.setFloat64(16, 0.0, true);

    const archive = this.group([
      this.data(i32LE(0)),
      this.data(i32LE(10809)),
      top,
      this.data(enc.encode(archiveInfo)),
      this.data(tsBuf),
      DATA_BIT,
    ]);
    // Patch header bytes in-place (headerBytes is chunk 0 inside ByteSink)
    this.headerBytes[5] = 0xff;
    this.headerBytes[6] = 0x00;
    this.headerBytes[7] = 0x01;
    new DataView(this.headerBytes.buffer).setBigUint64(8, archive, true);
  }

  finish(top: bigint, archiveInfo = '_ai_Application=AnyHair WebGPU;_ai_Description=Static UE Groom (cm)'): Blob {
    this.finalizeArchive(top, archiveInfo);
    return this.sink.toBlob('application/octet-stream');
  }

  finishBytes(top: bigint, archiveInfo = '_ai_Application=AnyHair WebGPU;_ai_Description=Static UE Groom (cm)'): Uint8Array {
    this.finalizeArchive(top, archiveInfo);
    return this.sink.toUint8Array();
  }
}

function geomMeta(scope: string, pod: number, extent = 1): string {
  const name = pod === POD_INT32 ? 'int32_t' : 'float32_t';
  const interp = extent > 1 ? 'interpretation=vector;' : '';
  return `arrayExtent=1;geoScope=${scope};${interp}isGeomParam=true;podExtent=${extent};podName=${name}`;
}

interface StrandPayload {
  cv: Int32Array;
  xyz: Float32Array;
  groups: Int32Array;
  ids: Int32Array;
  guideFlags: Int32Array;
  uv: Float32Array;
  width: Float32Array;
  rgb: Float32Array;
}

export function asBytes(arr: ArrayBufferView): Uint8Array {
  return new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
}

function buildPayload(
  offsets: Int32Array,
  positions: Float32Array,
  radius: Float32Array,
  rgba: Float32Array,
  rootUv: Float32Array,
  lockId: Int32Array,
  isGuide: boolean,
  firstCurveId: number,
): StrandPayload {
  const nCurves = offsets.length - 1;
  const nPts = positions.length / 3;
  const cv = new Int32Array(nCurves);
  const groups = new Int32Array(nCurves);
  const ids = new Int32Array(nCurves);
  const guideFlags = new Int32Array(nCurves);
  for (let c = 0; c < nCurves; c++) {
    cv[c] = offsets[c + 1] - offsets[c];
    groups[c] = Math.max(0, lockId[c]);
    ids[c] = firstCurveId + c;
    guideFlags[c] = isGuide ? 1 : 0;
  }

  // Blender (+Z up, meters) -> UE (+X forward, +Z up, centimeters): (-y, -x, z) * 100
  const xyz = new Float32Array(nPts * 3);
  const width = new Float32Array(nPts);
  const rgb = new Float32Array(nPts * 3);
  for (let i = 0; i < nPts; i++) {
    const x = positions[3 * i];
    const y = positions[3 * i + 1];
    const z = positions[3 * i + 2];
    xyz[3 * i] = -y * 100.0;
    xyz[3 * i + 1] = -x * 100.0;
    xyz[3 * i + 2] = z * 100.0;
    width[i] = Math.max(0, radius[i] * 2.0 * 100.0);
    rgb[3 * i] = rgba[4 * i];
    rgb[3 * i + 1] = rgba[4 * i + 1];
    rgb[3 * i + 2] = rgba[4 * i + 2];
  }

  return { cv, xyz, groups, ids, guideFlags, uv: new Float32Array(rootUv), width, rgb };
}

function writeCurveObject(w: OgawaWriter, name: string, data: StrandPayload) {
  const geom = (pName: string, values: ArrayBufferView, scope: string, pod = POD_F32, extent = 1) =>
    w.leaf(pName, pod, extent, asBytes(values), true, geomMeta(scope, pod, extent));

  const widthProp = geom('groom_width', data.width, 'vtx');
  const arb = w.compound('.arbGeomParams', [
    geom('groom_guide', data.guideFlags, 'uni', POD_INT32),
    geom('groom_group_id', data.groups, 'uni', POD_INT32),
    geom('groom_id', data.ids, 'uni', POD_INT32),
    geom('groom_root_uv', data.uv, 'uni', POD_F32, 2),
    widthProp,
    geom('groom_color', data.rgb, 'vtx', POD_F32, 3),
  ]);

  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < data.xyz.length; i += 3) {
    const x = data.xyz[i], y = data.xyz[i + 1], z = data.xyz[i + 2];
    if (x < minX) minX = x; if (y < minY) minY = y; if (z < minZ) minZ = z;
    if (x > maxX) maxX = x; if (y > maxY) maxY = y; if (z > maxZ) maxZ = z;
  }
  const bnds = new Float64Array([minX, minY, minZ, maxX, maxY, maxZ]);

  const widthAlias: PropNode = { ...widthProp, name: 'width' };
  const schema = w.compound('.geom', [
    w.leaf('.selfBnds', POD_F64, 6, asBytes(bnds), false, 'interpretation=box'),
    w.leaf('P', POD_F32, 3, asBytes(data.xyz), true, 'geoScope=vtx;interpretation=point'),
    w.leaf('nVertices', POD_INT32, 1, asBytes(data.cv), true),
    w.leaf('curveBasisAndType', POD_UINT8, 4, new Uint8Array([1, 0, 0, 0])),
    widthAlias,
    arb,
  ], CURVE_SCHEMA);

  return w.object(name, `${CURVE_SCHEMA};schemaObjTitle=AbcGeom_Curve_v2:.geom`, w.compound('', [schema]));
}

/** Write the solved native groom's raw control polygons as linear curves, without spline evaluation. */
export function exportGroomAlembic(groom: GroomBuffers, guidesOnly = false): Blob {
  const w = new OgawaWriter();
  const guides = buildPayload(
    groom.guideOffsets, groom.guidePositions, groom.guideRadius,
    groom.guideColor, groom.guideRootUv, groom.guideLockId, true, 0,
  );
  const children = [writeCurveObject(w, 'Guides', guides)];
  if (!guidesOnly && groom.renderCount > 0) {
    const render = buildPayload(
      groom.renderOffsets, groom.renderPositions, groom.renderRadius,
      groom.renderColor, groom.renderRootUv, groom.renderLockId, false, guides.ids.length,
    );
    children.push(writeCurveObject(w, 'RenderStrands', render));
  }

  const version = w.compound('.userProperties', [
    w.leaf('groom_version_major', POD_INT16, 1, i16LE(1)),
    w.leaf('groom_version_minor', POD_INT16, 1, i16LE(5)),
  ]);
  const ident = new Float64Array(16);
  ident[0] = ident[5] = ident[10] = ident[15] = 1.0;
  const xform = w.compound('.xform', [
    w.leaf('.inherits', POD_BOOL, 1, new Uint8Array([1])),
    w.leaf('.ops', POD_UINT8, 1, new Uint8Array([0x30])),
    w.leaf('.vals', POD_F64, 16, asBytes(ident)),
    version,
  ], XFORM_SCHEMA);

  const groomObj = w.object(
    'Groom',
    `${XFORM_SCHEMA};schemaObjTitle=AbcGeom_Xform_v3:.xform`,
    w.compound('', [xform]),
    children,
  );
  const top = w.object('', '', w.compound('', []), [groomObj]);
  return w.finish(top.pointer);
}

export function exportScalpObj(groom: GroomBuffers): Blob {
  const lines: string[] = ['# AnyHair WebGPU - Binding Scalp (Blender +Z up)'];
  for (let i = 0; i < groom.scalpVertexCount; i++) {
    lines.push(
      `v ${groom.scalpPositions[3 * i].toFixed(6)} ${groom.scalpPositions[3 * i + 1].toFixed(6)} ${groom.scalpPositions[3 * i + 2].toFixed(6)}`,
    );
  }
  for (let i = 0; i < groom.scalpVertexCount; i++) {
    lines.push(`vt ${groom.scalpUv[2 * i].toFixed(6)} ${groom.scalpUv[2 * i + 1].toFixed(6)}`);
  }
  for (let t = 0; t < groom.scalpTriangleCount; t++) {
    const a = groom.scalpIndices[3 * t] + 1;
    const b = groom.scalpIndices[3 * t + 1] + 1;
    const c = groom.scalpIndices[3 * t + 2] + 1;
    lines.push(`f ${a}/${a} ${b}/${b} ${c}/${c}`);
  }
  return new Blob([lines.join('\n') + '\n'], { type: 'text/plain;charset=utf-8' });
}

export function triggerDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}
