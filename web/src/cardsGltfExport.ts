import type { CardsAtlasPlane, CardsBuffers } from './types';

export interface CardsGltfMaterial {
  alphaMode: 'a2c' | 'mask' | 'blend';
  alphaCutoff: number;
  roughness: number;
  normalStrength: number;
}

const PNG_SIGNATURE = [137, 80, 78, 71, 13, 10, 26, 10];
const CRC_TABLE = Uint32Array.from({ length: 256 }, (_, i) => {
  for (let j = 0; j < 8; j++) i = (i >>> 1) ^ (i & 1 ? 0xedb88320 : 0);
  return i;
});

function pngChunk(out: Uint8Array<ArrayBuffer>, offset: number, type: string, bytes: number) {
  const view = new DataView(out.buffer);
  view.setUint32(offset, bytes);
  for (let i = 0; i < 4; i++) out[offset + 4 + i] = type.charCodeAt(i);
  return offset + 8;
}

function finishChunk(out: Uint8Array<ArrayBuffer>, start: number, end: number): number {
  let crc = 0xffffffff;
  for (let i = start - 4; i < end; i++) crc = (crc >>> 8) ^ CRC_TABLE[(crc ^ out[i]) & 255];
  new DataView(out.buffer).setUint32(end, (crc ^ 0xffffffff) >>> 0);
  return end + 4;
}

/** Deterministic RGBA8 PNG, filter 0 and zlib stored blocks. No canvas, color conversion or row flip. */
export function encodeCardsAtlasPng(plane: CardsAtlasPlane): Uint8Array<ArrayBuffer> {
  const { width, height, rgba8 } = plane;
  if (plane.rowOrder !== 0 || !Number.isInteger(width) || !Number.isInteger(height) ||
      width < 1 || height < 1 || width > 4096 || height > 4096 || rgba8.length !== width * height * 4) {
    throw new Error('Invalid Cards atlas: expected V0-first RGBA8.');
  }
  const rowBytes = width * 4;
  const rawLength = (rowBytes + 1) * height;
  const blockSize = 65535;
  const zlibLength = 2 + rawLength + Math.ceil(rawLength / blockSize) * 5 + 4;
  const out = new Uint8Array(8 + 25 + 12 + zlibLength + 12);
  const view = new DataView(out.buffer);
  out.set(PNG_SIGNATURE);
  const ihdr = pngChunk(out, 8, 'IHDR', 13);
  view.setUint32(ihdr, width);
  view.setUint32(ihdr + 4, height);
  out[ihdr + 8] = 8;
  out[ihdr + 9] = 6; // RGBA
  const idat = pngChunk(out, finishChunk(out, ihdr, ihdr + 13), 'IDAT', zlibLength);
  let cursor = idat;
  out[cursor++] = 0x78; out[cursor++] = 0x01;
  let s1 = 1, s2 = 0, x = -1, row = 0;
  for (let remaining = rawLength; remaining > 0;) {
    const size = Math.min(blockSize, remaining);
    remaining -= size;
    out[cursor++] = remaining === 0 ? 1 : 0;
    view.setUint16(cursor, size, true);
    view.setUint16(cursor + 2, size ^ 0xffff, true);
    cursor += 4;
    const stop = cursor + size;
    while (cursor < stop) {
      if (x === -1) { out[cursor++] = 0; x = 0; continue; }
      const n = Math.min(stop - cursor, rowBytes - x);
      const at = row * rowBytes + x;
      out.set(rgba8.subarray(at, at + n), cursor);
      cursor += n; x += n;
      if (x === rowBytes) { row++; x = -1; }
    }
    // A stored block can exceed 32-bit intermediate sums; JS number stays exact.
    for (let i = stop - size; i < stop; i++) { s1 += out[i]; s2 += s1; }
    s1 %= 65521; s2 %= 65521;
  }
  view.setUint32(cursor, s2 * 65536 + s1);
  const end = finishChunk(out, idat, cursor + 4);
  const iend = pngChunk(out, end, 'IEND', 0);
  finishChunk(out, iend, iend);
  return out;
}

export function exportCardsAtlasPng(plane: CardsAtlasPlane): Blob {
  return new Blob([encodeCardsAtlasPng(plane)], { type: 'image/png' });
}

const align4 = (n: number) => Math.ceil(n / 4) * 4;
const textEncoder = new TextEncoder();
const littleEndian = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1;

export function exportCardsGlb(cards: CardsBuffers, look: CardsGltfMaterial): Blob {
  const count = cards.stats.vertexCount;
  const indexCount = cards.indices.length;
  if (!Number.isSafeInteger(count) || count < 3 || cards.positions.length !== count * 3 || cards.normals.length !== count * 3 ||
      cards.tangents.length !== count * 4 || cards.uvs.length !== count * 2 || cards.colors.length !== count * 4 ||
      indexCount < 3 || indexCount % 3 || cards.indices.some(i => i >= count)) {
    throw new Error('Invalid Cards geometry for GLB export.');
  }
  const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
  const parts: BlobPart[] = [];
  const bufferViews: Array<{ buffer: number; byteOffset: number; byteLength: number; target?: number }> = [];
  let binLength = 0;
  const append = (bytes: Uint8Array<ArrayBuffer>, target?: number) => {
    const index = bufferViews.length;
    bufferViews.push({ buffer: 0, byteOffset: binLength, byteLength: bytes.byteLength, target });
    parts.push(bytes);
    const padded = align4(bytes.byteLength);
    if (padded !== bytes.byteLength) parts.push(new Uint8Array(padded - bytes.byteLength));
    binLength += padded;
    return index;
  };
  const words = (arr: Float32Array | Uint32Array, rotate = 0, bounds = false) => {
    if (!rotate && littleEndian && arr.buffer instanceof ArrayBuffer) {
      return new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
    }
    const result = new Uint8Array(arr.byteLength), dv = new DataView(result.buffer);
    for (let i = 0; i < arr.length; i++) {
      const k = rotate ? i % rotate : 0;
      const x = k === 1 ? arr[i + 1] : k === 2 ? -arr[i - 1] : arr[i];
      if (arr instanceof Uint32Array) dv.setUint32(i * 4, x, true);
      else dv.setFloat32(i * 4, x, true);
      if (bounds) { min[k] = Math.min(min[k], x); max[k] = Math.max(max[k], x); }
    }
    return result;
  };
  const attrib = (arr: Float32Array, type: string, rotate = 0, bounds = false) => ({
    bufferView: append(words(arr, rotate, bounds), 34962), componentType: 5126, count, type,
  });
  const position = { ...attrib(cards.positions, 'VEC3', 3, true), min, max };
  if (![...min, ...max].every(Number.isFinite)) throw new Error('Non-finite Cards bounds.');
  const accessors = [position, attrib(cards.normals, 'VEC3', 3), attrib(cards.tangents, 'VEC4', 4),
    attrib(cards.uvs, 'VEC2'), attrib(cards.colors, 'VEC4'),
    { bufferView: append(words(cards.indices), 34963), componentType: 5125, count: indexCount, type: 'SCALAR' }];
  const images: Array<{ bufferView: number; mimeType: string; name: string }> = [];
  const textures: Array<{ source: number; sampler: number }> = [];
  const map = (semantic: number, name: string) => {
    const plane = cards.atlasPlanes.find(p => p.semantic === semantic);
    if (!plane) return undefined;
    const index = textures.length;
    images.push({ bufferView: append(encodeCardsAtlasPng(plane)), mimeType: 'image/png', name });
    textures.push({ source: index, sampler: 0 });
    return { index };
  };
  const baseColorTexture = map(0x201, 'Albedo + Alpha');
  const normal = map(0x202, 'Tangent Normal + Flow');
  const alphaMode = cards.stats.materialMode === 1 || !baseColorTexture ? 'OPAQUE' : look.alphaMode === 'blend' ? 'BLEND' : 'MASK';
  const json = textEncoder.encode(JSON.stringify({
    asset: { version: '2.0', generator: 'AnyHair Studio Cards v2' }, scene: 0, scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0 }], meshes: [{ name: 'Hair Cards', primitives: [{ indices: 5, material: 0,
      attributes: { POSITION: 0, NORMAL: 1, TANGENT: 2, TEXCOORD_0: 3, COLOR_0: 4 } }] }],
    materials: [{ name: 'Hair Cards', doubleSided: true, alphaMode,
      alphaCutoff: alphaMode === 'MASK' ? look.alphaCutoff : undefined,
      pbrMetallicRoughness: { metallicFactor: 0, roughnessFactor: look.roughness, baseColorTexture },
      normalTexture: normal && { ...normal, scale: look.normalStrength },
    }],
    accessors, bufferViews, buffers: [{ byteLength: binLength }],
    images: images.length ? images : undefined, textures: textures.length ? textures : undefined,
    samplers: textures.length ? [{ magFilter: 9729, minFilter: 9729, wrapS: 33071, wrapT: 33071 }] : undefined,
  }));
  const jsonLength = align4(json.byteLength);
  const total = 28 + jsonLength + binLength;
  if (total > 0xffffffff) throw new Error('Cards GLB exceeds the 32-bit file size limit.');
  const header = new Uint8Array(20), binHeader = new Uint8Array(8);
  const h = new DataView(header.buffer), b = new DataView(binHeader.buffer);
  h.setUint32(0, 0x46546c67, true); // glTF
  h.setUint32(4, 2, true); h.setUint32(8, total, true);
  h.setUint32(12, jsonLength, true); h.setUint32(16, 0x4e4f534a, true); // JSON
  b.setUint32(0, binLength, true); b.setUint32(4, 0x004e4942, true); // BIN\0
  return new Blob([header, json, new Uint8Array(jsonLength - json.byteLength).fill(0x20), binHeader, ...parts],
    { type: 'model/gltf-binary' });
}
