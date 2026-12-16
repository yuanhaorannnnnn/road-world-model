import { surface } from "./surface.mjs";

self.onmessage = ({ data }) => {
  try {
    const mesh = surface(data);
    self.postMessage(mesh, [mesh.xyz.buffer, mesh.uv.buffer, mesh.indices.buffer, mesh.codes.buffer]);
  } catch (error) {
    self.postMessage({ error: error.message });
  }
};
