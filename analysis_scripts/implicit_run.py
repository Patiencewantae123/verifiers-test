"""Score RAGTruth's true-but-not-in-evidence test sentences (reviewer comment 8) with one released verifier.
Usage: python implicit_run.py REPO VERIFIER implicit_test.csv OUT.csv"""
import sys, types, importlib, torch, yaml, pandas as pd
REPO, KEY, IN, OUT = sys.argv[1:5]
torch.set_num_threads(4)
pkg = types.ModuleType("rv"); pkg.__path__ = [REPO + "/src/ragverifier"]; sys.modules["rv"] = pkg
V = importlib.import_module("rv.verifiers")
S = V.SequenceClassifierScorer(yaml.safe_load(open(REPO + "/configs/01_diagnose.yaml"))["verifiers"][KEY])
S.model = S.model.to(torch.bfloat16)
d = pd.read_csv(IN); out = []
with torch.inference_mode():
    for r in d.itertuples():
        out.append(1 - max(S.model(**V._pad([e], 0)).logits.float().softmax(-1)[0, S.support_index].item() for e in S.encode(r.ctx, r.sentence)))
d["score_" + KEY] = out
d.drop(columns=["ctx"]).to_csv(OUT, index=False); print("done", len(d))
