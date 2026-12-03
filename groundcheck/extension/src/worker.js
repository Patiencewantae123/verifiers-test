// Model worker: loads the NLI model with Transformers.js (ONNX Runtime Web, WebAssembly, CPU) and scores
// sentences. Running here keeps the side panel responsive, and terminating the worker stops a check.
//
// Messages in:  {type: "score", id, sentence, chunks}
// Messages out: {type: "progress", file, loaded, total} · {type: "ready"} · {type: "result", id, score, bestChunk}
//               {type: "error", id, message}
import { AutoModelForSequenceClassification, AutoTokenizer, env } from "../lib/transformers.min.js";
import { BATCH_SIZE, MODEL } from "./model.js";

env.allowLocalModels = false;
env.allowRemoteModels = true;
env.useBrowserCache = true;
// The WebAssembly runtime is bundled with the extension; extensions may not load code from the network.
env.backends.onnx.wasm.wasmPaths = { wasm: new URL("../lib/ort-wasm-simd-threaded.asyncify.wasm", import.meta.url).href };
env.backends.onnx.wasm.numThreads = 1; // extension pages are not cross-origin isolated

let loading = null;

function load() {
  if (!loading) {
    loading = (async () => {
      const progress_callback = (p) => {
        if (p.status === "progress" && p.total) {
          postMessage({ type: "progress", file: p.file, loaded: p.loaded, total: p.total });
        }
      };
      const options = { revision: MODEL.revision, progress_callback };
      const tokenizer = await AutoTokenizer.from_pretrained(MODEL.id, options);
      const model = await AutoModelForSequenceClassification.from_pretrained(MODEL.id, {
        ...options,
        dtype: MODEL.dtype,
        device: "wasm",
      });
      const labels = Object.entries(model.config.id2label).map(([i, name]) => [Number(i), String(name).toLowerCase()]);
      const entailment = labels.find(([, name]) => name.startsWith("entail"));
      if (!entailment) throw new Error(`${MODEL.id} has no "entailment" label`);
      postMessage({ type: "ready" });
      return { tokenizer, model, entailIndex: entailment[0] };
    })();
    loading.catch(() => {
      loading = null;
    });
  }
  return loading;
}

function softmax(row) {
  const top = Math.max(...row);
  const exps = row.map((x) => Math.exp(x - top));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((x) => x / sum);
}

/** Unsupported score in [0, 1]: 1 − the highest P(entailment | chunk, sentence) over the evidence
 *  chunks (premise = chunk, hypothesis = sentence). Returns the score and the best chunk's index. */
async function score(sentence, chunks) {
  const { tokenizer, model, entailIndex } = await load();
  let best = -1;
  let bestChunk = 0;
  for (let from = 0; from < chunks.length; from += BATCH_SIZE) {
    const batch = chunks.slice(from, from + BATCH_SIZE);
    const inputs = tokenizer(batch, { text_pair: batch.map(() => sentence), padding: true, truncation: true });
    const { logits } = await model(inputs);
    const [rows, classes] = logits.dims;
    const data = Array.from(logits.data);
    for (let i = 0; i < rows; i++) {
      const p = softmax(data.slice(i * classes, (i + 1) * classes))[entailIndex];
      if (p > best) {
        best = p;
        bestChunk = from + i;
      }
    }
  }
  return { score: 1 - best, bestChunk };
}

self.addEventListener("message", async ({ data }) => {
  try {
    if (data.type === "load") {
      await load();
    } else if (data.type === "score") {
      postMessage({ type: "result", id: data.id, ...(await score(data.sentence, data.chunks)) });
    }
  } catch (error) {
    postMessage({ type: "error", id: data.id, message: error?.message || String(error) });
  }
});
