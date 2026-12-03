// The verifier model. The revision pins an exact commit on the Hugging Face Hub, so a change to the
// model repository cannot change GroundCheck's behaviour without a new extension release.
export const MODEL = {
  id: "Xenova/nli-deberta-v3-xsmall", // ONNX port of cross-encoder/nli-deberta-v3-xsmall (Apache-2.0)
  revision: "2a4f614a701367a02d51389039afc998faeda637",
  dtype: "q8", // onnx/model_quantized.onnx, about 87 MB
  downloadMB: 90,
  label: "NLI DeBERTa-v3 xsmall (8-bit)",
};

/** Pairs scored in one model call. Larger batches are faster but use more memory. */
export const BATCH_SIZE = 8;
