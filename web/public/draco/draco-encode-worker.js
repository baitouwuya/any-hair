/* Off-thread Draco mesh encoder worker for AnyHair feedback uploads */
let modPromise = null;

function getDracoMod() {
  if (!modPromise) {
    modPromise = new Promise((resolve, reject) => {
      try {
        importScripts('./draco_encoder.js');
        if (typeof self.DracoEncoderModule !== 'function') {
          reject(new Error('DracoEncoderModule not loaded'));
          return;
        }
        let settled = false;
        const finish = (m) => {
          if (settled) return;
          settled = true;
          // Wrap Emscripten Module to avoid JS Promise thenable-unwrapping hang if m.then exists
          resolve({ mod: m });
        };
        const ret = self.DracoEncoderModule({
          onModuleLoaded: finish,
          onAbort: (w) => reject(new Error('Draco abort: ' + String(w))),
        });
        if (ret && typeof ret.Encoder === 'function') {
          finish(ret);
        }
      } catch (err) {
        reject(err);
      }
    });
  }
  return modPromise;
}

self.onmessage = async (ev) => {
  const { id, vertexCount, triangleCount, posYup, indices, normYup, uvFlip } = ev.data || {};
  try {
    const { mod } = await getDracoMod();
    const encoder = new mod.Encoder();
    const builder = new mod.MeshBuilder();
    const mesh = new mod.Mesh();
    const encodedData = new mod.DracoInt8Array();
    try {
      const dracoAttrs = {};
      dracoAttrs.POSITION = builder.AddFloatAttributeToMesh(mesh, mod.POSITION, vertexCount, 3, posYup);
      builder.AddFacesToMesh(mesh, triangleCount, indices);
      if (normYup && normYup.length === vertexCount * 3) {
        dracoAttrs.NORMAL = builder.AddFloatAttributeToMesh(mesh, mod.NORMAL, vertexCount, 3, normYup);
      }
      if (uvFlip && uvFlip.length === vertexCount * 2) {
        dracoAttrs.TEXCOORD_0 = builder.AddFloatAttributeToMesh(mesh, mod.TEX_COORD, vertexCount, 2, uvFlip);
      }
      encoder.SetSpeedOptions(6, 6);
      encoder.SetEncodingMethod(mod.MESH_EDGEBREAKER_ENCODING);
      encoder.SetAttributeQuantization(mod.POSITION, 14);
      encoder.SetAttributeQuantization(mod.NORMAL, 10);
      encoder.SetAttributeQuantization(mod.TEX_COORD, 12);

      const byteLen = encoder.EncodeMeshToDracoBuffer(mesh, encodedData);
      if (byteLen <= 0) throw new Error('Draco encoded 0 bytes');

      const out = new Uint8Array(byteLen);
      for (let i = 0; i < byteLen; i++) {
        out[i] = encodedData.GetValue(i) & 0xff;
      }
      self.postMessage({ id, ok: true, dracoBytes: out, dracoAttrs }, [out.buffer]);
    } finally {
      mod.destroy(encodedData);
      mod.destroy(mesh);
      mod.destroy(builder);
      mod.destroy(encoder);
    }
  } catch (err) {
    self.postMessage({ id, ok: false, error: err instanceof Error ? err.message : String(err) });
  }
};
