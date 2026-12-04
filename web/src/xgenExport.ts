/**
 * Pure TypeScript Maya XGen exporter (.abc curves + _scalp.abc PolyMesh + Maya loader .py)
 * bundled into a single zero-dependency .zip archive.
 * Ported 1:1 from addon/any_hair/core/xgen_export.py.
 *
 * Coordinate convention: Blender (+Z up, meters) -> Maya (+Y up, cm):
 *   (x, y, z) -> (x, z, -y) * 100.0
 */
import {
  asBytes,
  OgawaWriter,
  POD_BOOL,
  POD_F32,
  POD_F64,
  POD_INT32,
  POD_UINT32,
  POD_UINT8,
  XFORM_SCHEMA,
  type PropNode,
} from './alembicExport';
import type { GroomBuffers } from './types';

export type XGenProfile = 'XGEN_GUIDES' | 'XGEN_INTERACTIVE';

const CURVES_SCHEMA = 'AbcGeom_Curve_v2';
const POLYMESH_SCHEMA = 'AbcGeom_PolyMesh_v1';
const XGEN_ARCHIVE_INFO = '_ai_Application=AnyHair;_ai_Description=Maya XGen (Y-up cm)';
const LINEAR_BASIS = new Uint8Array([1, 0, 0, 0]);
const CUBIC_BSPLINE_BASIS = new Uint8Array([0, 0, 2, 2]);
const textEnc = new TextEncoder();

function xgenGeomMeta(
  scope: string,
  podName: string,
  extent: number,
  interpretation = '',
  sourceName = '',
): string {
  let tags = `arrayExtent=1;geoScope=${scope};`;
  if (interpretation) tags += `interpretation=${interpretation};`;
  tags += `isGeomParam=true;podExtent=${extent};podName=${podName}`;
  if (sourceName) tags += `;sourceName=${sourceName}`;
  return tags;
}

function buildClampedKnots(counts: Int32Array): Float32Array {
  let totalPts = 0;
  for (let i = 0; i < counts.length; i++) totalPts += counts[i];
  const knots = new Float32Array(totalPts + 4 * counts.length);
  let off = 0;
  for (let c = 0; c < counts.length; c++) {
    const n = counts[c];
    const maxK = n - 3;
    knots[off] = 0;
    knots[off + 1] = 0;
    knots[off + 2] = 0;
    knots[off + 3] = 0;
    for (let k = 1; k < maxK; k++) {
      knots[off + 3 + k] = k;
    }
    knots[off + n] = maxK;
    knots[off + n + 1] = maxK;
    knots[off + n + 2] = maxK;
    knots[off + n + 3] = maxK;
    off += n + 4;
  }
  return knots;
}

function computeBounds6(xyz: Float32Array): Float64Array {
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < xyz.length; i += 3) {
    const x = xyz[i], y = xyz[i + 1], z = xyz[i + 2];
    if (x < minX) minX = x; if (y < minY) minY = y; if (z < minZ) minZ = z;
    if (x > maxX) maxX = x; if (y > maxY) maxY = y; if (z > maxZ) maxZ = z;
  }
  return new Float64Array([minX, minY, minZ, maxX, maxY, maxZ]);
}

function writeIdentityRoot(
  w: OgawaWriter,
  rootName: string,
  child: { header: Uint8Array; pointer: bigint; key: Uint8Array },
): Uint8Array {
  const ident = new Float64Array(16);
  ident[0] = ident[5] = ident[10] = ident[15] = 1.0;
  const xform = w.compound('.xform', [
    w.leaf('.inherits', POD_BOOL, 1, new Uint8Array([1])),
    w.leaf('.ops', POD_UINT8, 1, new Uint8Array([0x30])),
    w.leaf('.vals', POD_F64, 16, asBytes(ident)),
  ], XFORM_SCHEMA);
  const root = w.object(
    rootName,
    `${XFORM_SCHEMA};schemaObjTitle=AbcGeom_Xform_v3:.xform`,
    w.compound('', [xform]),
    [child],
  );
  const top = w.object('', '', w.compound('', []), [root]);
  return w.finishBytes(top.pointer, XGEN_ARCHIVE_INFO);
}

export function buildXGenCurvesAbcBytes(
  groom: GroomBuffers,
  profile: XGenProfile,
  rootName: string,
  scaleCm = 100.0,
): Uint8Array {
  const useGuides = profile === 'XGEN_GUIDES';
  const offsets = useGuides ? groom.guideOffsets : groom.renderOffsets;
  const positions = useGuides ? groom.guidePositions : groom.renderPositions;
  const radius = useGuides ? groom.guideRadius : groom.renderRadius;
  const rgba = useGuides ? groom.guideColor : groom.renderColor;
  const rootUv = useGuides ? groom.guideRootUv : groom.renderRootUv;
  const lockId = useGuides ? groom.guideLockId : groom.renderLockId;

  const nCurves = offsets.length - 1;
  const nPts = positions.length / 3;
  const counts = new Int32Array(nCurves);
  const ids = new Int32Array(nCurves);
  const groups = new Int32Array(nCurves);
  let minCount = Infinity;
  for (let c = 0; c < nCurves; c++) {
    const cnt = offsets[c + 1] - offsets[c];
    counts[c] = cnt;
    if (cnt < minCount) minCount = cnt;
    ids[c] = c;
    groups[c] = Math.max(0, lockId[c]);
  }
  const degree = minCount >= 4 ? 3 : 1;

  // Blender (+Z up, meters) -> Maya (+Y up, cm): (x, z, -y) * scaleCm
  const xyz = new Float32Array(nPts * 3);
  const width = new Float32Array(nPts);
  const rgb = new Float32Array(nPts * 3);
  for (let i = 0; i < nPts; i++) {
    const x = positions[3 * i];
    const y = positions[3 * i + 1];
    const z = positions[3 * i + 2];
    xyz[3 * i] = x * scaleCm;
    xyz[3 * i + 1] = z * scaleCm;
    xyz[3 * i + 2] = -y * scaleCm;
    width[i] = Math.max(0, radius[i] * 2.0 * scaleCm);
    rgb[3 * i] = rgba[4 * i];
    rgb[3 * i + 1] = rgba[4 * i + 1];
    rgb[3 * i + 2] = rgba[4 * i + 2];
  }
  const uv = new Float32Array(rootUv);

  const w = new OgawaWriter();
  const param = (
    name: string,
    values: ArrayBufferView,
    scope: string,
    extent = 1,
    integer = false,
    interpretation = '',
  ): PropNode =>
    w.leaf(
      name,
      integer ? POD_INT32 : POD_F32,
      extent,
      asBytes(values),
      true,
      xgenGeomMeta(scope, integer ? 'int32_t' : 'float32_t', extent, interpretation),
    );

  const widthProp = param('width', width, 'vtx', 1);
  const uvProp = param('uv', uv, 'uni', 2, false, 'vector');
  const arb = w.compound('.arbGeomParams', [
    { ...uvProp, name: 'groom_root_uv' },
    { ...widthProp, name: 'groom_width' },
    param('groom_id', ids, 'uni', 1, true),
    param('groom_group_id', groups, 'uni', 1, true),
    param('groom_color', rgb, 'vtx', 3, false, 'rgb'),
  ]);

  const geomMetaStr = `schema=${CURVES_SCHEMA};schemaBaseType=AbcGeom_GeomBase_v1`;
  const fields: PropNode[] = [
    w.leaf('.selfBnds', POD_F64, 6, asBytes(computeBounds6(xyz)), false, 'interpretation=box'),
    w.leaf('P', POD_F32, 3, asBytes(xyz), true, 'geoScope=vtx;interpretation=point'),
    w.leaf('nVertices', POD_INT32, 1, asBytes(counts), true),
    w.leaf('curveBasisAndType', POD_UINT8, 4, degree === 3 ? CUBIC_BSPLINE_BASIS : LINEAR_BASIS),
    widthProp,
    uvProp,
    arb,
  ];
  if (degree === 3) {
    fields.push(w.leaf('.knots', POD_F32, 1, asBytes(buildClampedKnots(counts)), true));
  }

  const geom = w.compound('.geom', fields, geomMetaStr);
  const curveObj = w.object(
    useGuides ? 'Guides' : 'InteractiveGroom',
    `${geomMetaStr};schemaObjTitle=${CURVES_SCHEMA}:.geom`,
    w.compound('', [geom]),
  );
  return writeIdentityRoot(w, rootName, curveObj);
}

export function buildXGenScalpAbcBytes(
  groom: GroomBuffers,
  rootName: string,
  scaleCm = 100.0,
): Uint8Array {
  const vCount = groom.scalpVertexCount;
  const tCount = groom.scalpTriangleCount;
  const verts = new Float32Array(vCount * 3);
  for (let i = 0; i < vCount; i++) {
    verts[3 * i] = groom.scalpPositions[3 * i] * scaleCm;
    verts[3 * i + 1] = groom.scalpPositions[3 * i + 2] * scaleCm;
    verts[3 * i + 2] = -groom.scalpPositions[3 * i + 1] * scaleCm;
  }

  // Smooth unit vertex normals in Maya Y-up space
  const vNorms = new Float32Array(vCount * 3);
  for (let t = 0; t < tCount; t++) {
    const a = groom.scalpIndices[3 * t];
    const b = groom.scalpIndices[3 * t + 1];
    const c = groom.scalpIndices[3 * t + 2];
    const ax = verts[3 * a], ay = verts[3 * a + 1], az = verts[3 * a + 2];
    const e1x = verts[3 * b] - ax, e1y = verts[3 * b + 1] - ay, e1z = verts[3 * b + 2] - az;
    const e2x = verts[3 * c] - ax, e2y = verts[3 * c + 1] - ay, e2z = verts[3 * c + 2] - az;
    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;
    for (const vi of [a, b, c]) {
      vNorms[3 * vi] += nx;
      vNorms[3 * vi + 1] += ny;
      vNorms[3 * vi + 2] += nz;
    }
  }
  for (let i = 0; i < vCount; i++) {
    const nx = vNorms[3 * i], ny = vNorms[3 * i + 1], nz = vNorms[3 * i + 2];
    const len = Math.hypot(nx, ny, nz);
    if (len > 1e-12) {
      vNorms[3 * i] = nx / len;
      vNorms[3 * i + 1] = ny / len;
      vNorms[3 * i + 2] = nz / len;
    } else {
      vNorms[3 * i] = 0;
      vNorms[3 * i + 1] = 1;
      vNorms[3 * i + 2] = 0;
    }
  }

  // Maya & Blender reverse on-disk PolyMesh corner order on import: emit (c, b, a) per triangle
  const faceCounts = new Int32Array(tCount);
  const faceIndices = new Int32Array(tCount * 3);
  const uvIndices = new Uint32Array(tCount * 3);
  const cornerNormals = new Float32Array(tCount * 9);
  for (let t = 0; t < tCount; t++) {
    faceCounts[t] = 3;
    const i0 = groom.scalpIndices[3 * t];
    const i1 = groom.scalpIndices[3 * t + 1];
    const i2 = groom.scalpIndices[3 * t + 2];
    const rev = [i2, i1, i0];
    for (let k = 0; k < 3; k++) {
      const vi = rev[k];
      const dst = 3 * t + k;
      faceIndices[dst] = vi;
      uvIndices[dst] = vi >>> 0;
      cornerNormals[3 * dst] = vNorms[3 * vi];
      cornerNormals[3 * dst + 1] = vNorms[3 * vi + 1];
      cornerNormals[3 * dst + 2] = vNorms[3 * vi + 2];
    }
  }

  const w = new OgawaWriter();
  const uvMeta = xgenGeomMeta('fvr', 'float32_t', 2, 'vector', 'UVMap');
  const uvCompound = w.compound('uv', [
    w.leaf('.vals', POD_F32, 2, asBytes(groom.scalpUv), true, uvMeta),
    w.leaf('.indices', POD_UINT32, 1, asBytes(uvIndices), true),
  ], uvMeta);

  const geomMetaStr = `schema=${POLYMESH_SCHEMA};schemaBaseType=AbcGeom_GeomBase_v1`;
  const geom = w.compound('.geom', [
    w.leaf('.selfBnds', POD_F64, 6, asBytes(computeBounds6(verts)), false, 'interpretation=box'),
    w.leaf('P', POD_F32, 3, asBytes(verts), true, 'geoScope=vtx;interpretation=point'),
    w.leaf('.faceIndices', POD_INT32, 1, asBytes(faceIndices), true),
    w.leaf('.faceCounts', POD_INT32, 1, asBytes(faceCounts), true),
    uvCompound,
    w.leaf('N', POD_F32, 3, asBytes(cornerNormals), true, xgenGeomMeta('fvr', 'float32_t', 3, 'normal')),
  ], geomMetaStr);

  const scalpObj = w.object(
    'Scalp',
    `${geomMetaStr};schemaObjTitle=${POLYMESH_SCHEMA}:.geom`,
    w.compound('', [geom]),
  );
  return writeIdentityRoot(w, rootName, scalpObj);
}

const MAYA_LOADER_BODY = `
import os
import re

import maya.cmds as cmds


def _path(filename):
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)


def _load_plugin(plugin):
    try:
        loaded = cmds.pluginInfo(plugin, query=True, loaded=True)
    except RuntimeError:
        loaded = False
    if not loaded:
        cmds.loadPlugin(plugin, quiet=True)


def _shapes(group, kind):
    return cmds.ls(group, dag=True, type=kind, noIntermediate=True, long=True) or []


def _import(filename, group, kind):
    path = _path(filename)
    if not os.path.isfile(path):
        raise RuntimeError("Missing Alembic file: " + path)
    before = set(_shapes(group, kind))
    cmds.AbcImport(path, mode="import", reparent=group)
    shapes = [shape for shape in _shapes(group, kind) if shape not in before]
    if not shapes:
        raise RuntimeError("Alembic import created no {0} shapes: {1}".format(kind, path))
    return shapes


def _classic(scalp, curves, name):
    import xgenm as xg

    palette = name + "_Collection"
    cmds.select(scalp + ".f[*]", replace=True)
    description = xg.createDescription(palette, name + "_Description",
                                       "SplinePrimitive", "RandomGenerator", "RendermanRenderer", "Guides")
    if not description:
        raise RuntimeError("XGen could not create the Classic description on " + scalp)
    if not xg.boundGeometry(palette, description):
        cmds.select(scalp + ".f[*]", replace=True)
        xg.modifyFaceBinding(palette, description, "Append")
    if not xg.boundGeometry(palette, description):
        raise RuntimeError("XGen could not bind the Classic description to " + scalp)
    cmds.select(curves, replace=True)
    try:
        syntax = cmds.help("xgmCurveToGuide", syntaxOnly=True) or ""
        flags = set(re.findall(r"-([A-Za-z][A-Za-z0-9]*)", syntax))
        if "description" not in flags:
            raise RuntimeError("xgmCurveToGuide has no description flag in this Maya build")
        options = {"description": description}
        if "palette" in flags:
            options["palette"] = palette
        cmds.xgmCurveToGuide(**options)
        if len(xg.descriptionGuides(description) or []) != len(curves):
            raise RuntimeError("the imported curve and generated guide counts differ")
        xg.initInterpolation(palette, description)
    except (AttributeError, RuntimeError, TypeError) as exc:
        cmds.warning("AnyHair: {0}. In the XGen Editor choose {1} > Utilities > Curves to Guides, "
                     "use Base Proximity, then click Add Guides for the selected curves. "
                     "Check existing guides before retrying.".format(exc, description))
    return description


def _interactive(scalp, curves, group, name):
    cmds.select(scalp, replace=True)
    created = cmds.xgmCreateSplineDescription(createDefaultHair=True, name=name + "_Description")
    shapes = _shapes(created, "xgmSplineDescription")
    if len(shapes) != 1:
        raise RuntimeError("Expected one XGen Interactive Groom description")
    description = shapes[0]
    history = cmds.listHistory(description) or []
    bases = [node for node in history if cmds.nodeType(node) == "xgmSplineBase"]
    if len(bases) != 1:
        raise RuntimeError("Expected one XGen Interactive Groom base bound to the scalp")
    base = bases[0]
    source = base + ".outSplineData"
    outlets = cmds.listConnections(source, source=False, destination=True, plugs=True) or []
    if len(outlets) != 1:
        raise RuntimeError("Expected one output connection on the new XGen base")
    converter = None
    try:
        converter = cmds.createNode("xgmCurveToSpline", name=name + "_CurveToSpline")
        cmds.connectAttr(source, converter + ".inSplineData")
        cmds.connectAttr(base + ".outMeshData", converter + ".inMeshData")
        for index, curve in enumerate(curves):
            cmds.connectAttr(curve + ".worldSpace[0]", "{0}.inputCurves[{1}]".format(converter, index))
        cmds.connectAttr(converter + ".outSplineData", outlets[0], force=True)
    except (AttributeError, RuntimeError, TypeError) as exc:
        if converter:
            cmds.delete(converter)
        cmds.warning("AnyHair: {0}. Add a Curve to Spline modifier in the Interactive Groom Editor. "
                     "Set Input From to Cache and choose {1}".format(exc, _path(CURVE_FILE)))
    transform = cmds.listRelatives(description, parent=True, fullPath=True)[0]
    return cmds.parent(transform, group)[0]


def main(scalp=None):
    """Import this groom. If the scalp sidecar was omitted, select a matching mesh first."""
    if cmds.upAxis(query=True, axis=True).lower() != "y":
        raise RuntimeError("Import this groom into a Y-up Maya scene")
    if not SCALP_FILE:
        selection = _shapes(scalp, "mesh") if scalp else (
            cmds.ls(selection=True, dag=True, type="mesh", noIntermediate=True, long=True) or [])
        if len(selection) != 1:
            raise RuntimeError("Select the matching binding scalp mesh before running the loader")
        scalp = selection[0]
    _load_plugin("AbcImport")
    _load_plugin("xgenToolkit")
    group = cmds.ls(cmds.group(empty=True, world=True, name=GROUP_NAME), long=True)[0]
    name = group.rsplit("|", 1)[-1]
    if SCALP_FILE:
        scalp, = _import(SCALP_FILE, group, "mesh")
    curves = _import(CURVE_FILE, group, "nurbsCurve")
    if PROFILE == "XGEN_GUIDES":
        return _classic(scalp, curves, name)
    return _interactive(scalp, curves, group, name)


if __name__ == "__main__":
    main()
`;

export function buildMayaLoaderScript(
  curveFilename: string,
  scalpFilename: string | null,
  profile: XGenProfile,
  groupName: string,
): string {
  const pyStr = (s: string | null) => (s === null ? 'None' : JSON.stringify(s));
  return (
    '"""Import an AnyHair groom in Maya with runpy.run_path(path, run_name="__main__").\n\n' +
    'Keep this script beside the Alembic archives. For direct Interactive Groom cache\n' +
    'input, use the curve archive in a Curve to Spline modifier on the bound scalp.\n' +
    '"""\n\n' +
    `PROFILE = ${pyStr(profile)}\n` +
    `CURVE_FILE = ${pyStr(curveFilename)}\n` +
    `SCALP_FILE = ${pyStr(scalpFilename)}\n` +
    `GROUP_NAME = ${pyStr(groupName)}\n` +
    MAYA_LOADER_BODY
  );
}

// IEEE 802.3 CRC-32 lookup table for zero-dependency PKZIP archive creation
const CRC32_TABLE = (() => {
  const tbl = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    }
    tbl[i] = c >>> 0;
  }
  return tbl;
})();

function crc32(bytes: Uint8Array): number {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    c = CRC32_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

/** Build a standard uncompressed (STORE) PKZIP Blob from named byte entries. */
function buildZipBlob(entries: Array<{ name: string; data: Uint8Array }>): Blob {
  const localParts: Uint8Array[] = [];
  const centralParts: Uint8Array[] = [];
  let offset = 0;

  for (const entry of entries) {
    const nameBytes = textEnc.encode(entry.name);
    const data = entry.data;
    const sum = crc32(data);
    const size = data.byteLength >>> 0;

    // Local file header (30 bytes + filename)
    const lh = new Uint8Array(30 + nameBytes.length);
    const ldv = new DataView(lh.buffer);
    ldv.setUint32(0, 0x04034b50, true);
    ldv.setUint16(4, 20, true);      // version needed: 2.0
    ldv.setUint16(6, 0x0800, true);  // UTF-8 filename flag
    ldv.setUint16(8, 0, true);       // compression: STORE
    ldv.setUint16(10, 0, true);      // mod time
    ldv.setUint16(12, 0x5421, true); // mod date
    ldv.setUint32(14, sum, true);
    ldv.setUint32(18, size, true);
    ldv.setUint32(22, size, true);
    ldv.setUint16(26, nameBytes.length, true);
    ldv.setUint16(28, 0, true);
    lh.set(nameBytes, 30);
    localParts.push(lh, data);

    // Central directory header (46 bytes + filename)
    const ch = new Uint8Array(46 + nameBytes.length);
    const cdv = new DataView(ch.buffer);
    cdv.setUint32(0, 0x02014b50, true);
    cdv.setUint16(4, 20, true);
    cdv.setUint16(6, 20, true);
    cdv.setUint16(8, 0x0800, true);
    cdv.setUint16(10, 0, true);
    cdv.setUint16(12, 0, true);
    cdv.setUint16(14, 0x5421, true);
    cdv.setUint32(16, sum, true);
    cdv.setUint32(20, size, true);
    cdv.setUint32(24, size, true);
    cdv.setUint16(28, nameBytes.length, true);
    cdv.setUint16(30, 0, true);
    cdv.setUint16(32, 0, true);
    cdv.setUint16(34, 0, true);
    cdv.setUint16(36, 0, true);
    cdv.setUint32(38, 0, true);
    cdv.setUint32(42, offset >>> 0, true);
    ch.set(nameBytes, 46);
    centralParts.push(ch);

    offset += lh.byteLength + size;
  }

  let cdSize = 0;
  for (const ch of centralParts) cdSize += ch.byteLength;

  // End of central directory record (22 bytes)
  const eocd = new Uint8Array(22);
  const edv = new DataView(eocd.buffer);
  edv.setUint32(0, 0x06054b50, true);
  edv.setUint16(4, 0, true);
  edv.setUint16(6, 0, true);
  edv.setUint16(8, entries.length, true);
  edv.setUint16(10, entries.length, true);
  edv.setUint32(12, cdSize >>> 0, true);
  edv.setUint32(16, offset >>> 0, true);
  edv.setUint16(20, 0, true);

  return new Blob([...localParts, ...centralParts, eocd] as BlobPart[], { type: 'application/zip' });
}

export function exportXGenBundleZip(
  groom: GroomBuffers,
  baseName: string,
  profile: XGenProfile,
): { blob: Blob; filename: string } {
  const safeStem = baseName.replace(/[^A-Za-z0-9_]+/g, '_').replace(/^_+|_+$/g, '') || 'Groom';
  const suffix = profile === 'XGEN_GUIDES' ? 'xgen_guides' : 'xgen_interactive';
  const stem = `${safeStem}_${suffix}`;
  const groupName = `AnyHair_XGen_${safeStem}`;
  const curveFile = `${stem}.abc`;
  const hasScalp = groom.scalpVertexCount > 0 && groom.scalpTriangleCount > 0;
  const scalpFile = hasScalp ? `${stem}_scalp.abc` : null;
  const scriptFile = `${stem}_maya_xgen.py`;

  const entries: Array<{ name: string; data: Uint8Array }> = [
    {
      name: curveFile,
      data: buildXGenCurvesAbcBytes(groom, profile, `${groupName}_curves`),
    },
  ];
  if (scalpFile) {
    entries.push({
      name: scalpFile,
      data: buildXGenScalpAbcBytes(groom, `${groupName}_scalp`),
    });
  }
  entries.push({
    name: scriptFile,
    data: textEnc.encode(buildMayaLoaderScript(curveFile, scalpFile, profile, groupName)),
  });

  return {
    blob: buildZipBlob(entries),
    filename: `${stem}.zip`,
  };
}
