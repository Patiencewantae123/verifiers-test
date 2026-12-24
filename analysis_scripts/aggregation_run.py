"""Evidence-aggregation experiment (reviewer comment 4).

Re-scores sentences whose evidence needs more than one chunk and keeps every chunk score, so
that aggregation rules can be compared with the same weights. Uses the repository's own
adapters and pinned model revisions. Usage: python aggregation_run.py REPO VERIFIER OUT.jsonl [N [SENTENCES.csv]]
"""
import json, random, sys, time, types, importlib, os
import pandas as pd, torch, yaml
REPO, KEY, OUT = sys.argv[1:4]
torch.set_num_threads(int(os.environ.get("THREADS", "4")))
pkg = types.ModuleType("rv"); pkg.__path__ = [REPO + "/src/ragverifier"]; sys.modules["rv"] = pkg
V = importlib.import_module("rv.verifiers")
cfg = yaml.safe_load(open(REPO + "/configs/01_diagnose.yaml"))["verifiers"][KEY]
make = {"factcg": V.SequenceClassifierScorer, "nli": V.SequenceClassifierScorer,
        "minicheck_encoder": V.SequenceClassifierScorer, "minicheck_t5": V.MiniCheckT5Scorer,
        "alignscore": V.AlignScoreScorer}[cfg["kind"]]
S = make(cfg); S.place()
if cfg["kind"] in ("factcg", "nli"): sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import fast_deberta; fast_deberta.patch()
S.model = S.model.to(torch.bfloat16)   # CPU speed; the maximum rule is checked against the released scores
if cfg["kind"] == "nli":
    lab = {k.lower(): int(v) for k, v in S.model.config.label2id.items()}
    def fwd(batch):
        p = S.model(**V._pad(batch, S.tokenizer.pad_token_id)).logits.float().softmax(-1)
        return [(a, b) for a, b in zip(p[:, S.support_index].tolist(),
                p[:, lab["contradiction"]].tolist() if "contradiction" in lab else [None] * len(p))]
else:
    def fwd(batch):                                   # same as the adapters, softmax in float32
        x = V._pad(batch, S.tokenizer.pad_token_id)
        if cfg["kind"] == "minicheck_t5":
            z = S.model(**x, decoder_input_ids=torch.zeros((len(batch), 1), dtype=torch.long)).logits[:, 0, [3, 209]]
        else:
            z = S.model(**x).logits
        return [(a, None) for a in z.float().softmax(-1)[:, 1].tolist()]
d = pd.read_csv(REPO + "/outputs/merged/confirmatory_all_sets.csv")
d = d[((d.eval_set == "faithbench") | ((d.eval_set == "ragtruth_test") & d.task.isin(["Summary", "QA"])))]
done = set()
if os.path.exists(OUT): done = {json.loads(l)["example_id"] for l in open(OUT)}
rows = [r for r in d.itertuples() if len(S.chunks(r.context)) > 1]
print(KEY, "to score", len(rows), "inputs", sum(len(S.chunks(r.context)) for r in rows), flush=True)
random.Random(20261224).shuffle(rows)   # a fixed order, so that the first N are a random sample
real_chunks = S.chunks
if len(sys.argv) > 5:                   # every supported sentence whose support is split over chunks (list from revision_analysis.py)
    sp = pd.read_csv(sys.argv[5]).query("eval_set in ['ragtruth_test', 'faithbench'] and y == 0"); sp = set(sp.example_id[sp["split_" + KEY] == True]); rows = [r for r in rows if r.example_id in sp]
if len(sys.argv) > 4: rows = rows[:int(sys.argv[4])]
rows = [r for r in rows if r.example_id not in done]
sep = "\n" if cfg["kind"] == "factcg" else " "
if cfg["kind"] == "nli": S.max_length = 2048      # joint inputs must not be truncated (relative positions)
t0 = time.time()
def run(context_list, sentence):
    out = []
    for c in context_list:
        S.chunks = lambda _c, c=c: [c]
        out.append(S.encode(c, sentence)[0])
    S.chunks = real_chunks
    with torch.inference_mode():
        res = []
        for e in out: res += fwd([e])
    return res
with open(OUT, "a") as f:
    for i, r in enumerate(rows):
        ch = real_chunks(r.context); p = run(ch, r.sentence)
        top = sorted(sorted(range(len(ch)), key=lambda k: -p[k][0])[:2])
        joint = run([sep.join(ch[k] for k in top)], r.sentence)[0]
        whole = joint if len(ch) == 2 else run([sep.join(ch)], r.sentence)[0]
        f.write(json.dumps(dict(example_id=r.example_id, eval_set=r.eval_set, task=r.task, y=int(r.is_unsupported),
            support=[a for a, _ in p], contra=[b for _, b in p], joint=joint[0], whole=whole[0],
            released=getattr(r, "score_" + KEY, None))) + "\n"); f.flush()
        if i % 50 == 0: print(i, len(rows), round(time.time() - t0), flush=True)
