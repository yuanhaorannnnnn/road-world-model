import { compareViews } from "./overlap.mjs";

self.onmessage = async ({ data }) => {
  try {
    const result = await compareViews(data.a, data.b);
    self.postMessage(
      result,
      result.colors.map((v) => v.buffer),
    );
  } catch (error) {
    self.postMessage({ error: error.message });
  }
};
