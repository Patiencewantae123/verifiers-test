"""Compare the released scores with the authors' own inference code (reviewer 2, comment 8).

Usage: python upstream_check.py REPO UPSTREAM_DIR KEY OUT.csv
UPSTREAM_DIR holds clones of MiniCheck (b58b9fa), AlignScore (a0936d5) and FactCG (41f1854); LettuceDetect is the
published package (0.2.3); HHEM uses the code in its own model repository. Model revisions are those of
configs/01_diagnose.yaml. Only the revision, the cache folder and unused parts (spaCy) of the original code are redirected.
"""
import os, sys, types, time, pandas as pd, torch, yaml, transformers
if not hasattr(torch.jit, "script"): torch.jit.script = lambda f, *a, **k: f      # removed from recent PyTorch; only compiles, does not change results
REPO, UP, KEY, OUT = sys.argv[1:5]
torch.set_num_threads(4)
cfg = yaml.safe_load(open(REPO + "/configs/01_diagnose.yaml"))["verifiers"][KEY]
d = pd.read_csv(REPO + "/outputs/merged/confirmatory_all_sets.csv")
g = d.eval_set + ":" + d.task.where(d.eval_set == "ragtruth_test", "")
s = d[d.eval_set.isin(["ragtruth_test", "halu_eval_single", "faithbench"])].groupby(g).sample(10, random_state=20261224)
REV = {cfg["model"]: cfg["revision"]}
if "backbone" in cfg: REV[cfg["backbone"]] = cfg["backbone_revision"]
if "foundation" in cfg: REV[cfg["foundation"]] = cfg["foundation_revision"]
def pin(cls):
    f = cls.from_pretrained.__func__
    def g(c, name, *a, **k):
        if name in REV: k["revision"] = REV[name]; k.pop("cache_dir", None); k.pop("device_map", None)
        return f(c, name, *a, **k)
    cls.from_pretrained = classmethod(g)
for n in ("AutoConfig", "AutoTokenizer", "AutoModelForSequenceClassification", "AutoModelForSeq2SeqLM", "AutoModelForTokenClassification", "AutoModel"):
    pin(getattr(transformers, n))
# SAMECHUNK=1 repeats the comparison for the sentences that differed, feeding this study's evidence chunks to the authors' model
# code: if the differences vanish, they come from chunk borders alone.
SAME = os.environ.get("SAMECHUNK")
if SAME:
    sys.path.insert(0, REPO + "/src"); from ragverifier.sentences import split_sentences_with_offsets; from ragverifier.verifiers import split_into_chunks, word_token_count, word_count
    import nltk, nltk.tokenize
    s = s[s.example_id.isin(pd.read_csv(OUT.replace("_samechunk", "")).query("diff > .001").example_id)]
    nltk.sent_tokenize = nltk.tokenize.sent_tokenize = lambda t, *a, **k: [x for x, _, _ in split_sentences_with_offsets(t)]
def by_chunk(score, count):
    """Highest support over this study's chunks, each scored by the authors' code."""
    out = []
    for c, x in zip(ctx, sent): k = split_into_chunks(c, cfg["chunk_size"], count); out.append(max(float(v) for v in score(k, [x] * len(k))))
    return out
ctx, sent = s.context.tolist(), s.sentence.tolist()
def run():
    if KEY.startswith("minicheck"):
        sys.path.insert(0, UP + "/MiniCheck"); from minicheck.minicheck import MiniCheck
        m = MiniCheck(model_name={"minicheck_deberta": "deberta-v3-large", "minicheck_flan_t5": "flan-t5-large"}[KEY], batch_size=4)
        if SAME: return by_chunk(lambda k, x: m.model.inference(k, x)["support_prob_per_chunk"], word_count if "t5" in KEY else lambda t: len(m.model.tokenizer(t, add_special_tokens=False)["input_ids"]))
        return m.score(docs=ctx, claims=sent)[1]
    if KEY == "factcg":
        sys.path.insert(0, UP + "/FactCG"); from factcg.inference import Inferencer
        if SAME: Inferencer.chunking_src = lambda self, src: split_into_chunks(src, cfg["chunk_size"], word_token_count, joiner="\n")
        m = Inferencer(batch_size=4); return m.batch_inference(ctx, sent)[0]
    if KEY == "alignscore_large":
        setattr(sys.modules["transformers"], "AdamW", torch.optim.AdamW)
        import spacy; spacy.load = lambda *a, **k: None        # used by SMART only
        from huggingface_hub import hf_hub_download
        R = transformers.RobertaModel; blank = lambda c, name: c(transformers.AutoConfig.from_pretrained("FacebookAI/roberta-large"))
        for c in (transformers.RobertaModel, transformers.RobertaForMaskedLM): c.from_pretrained = classmethod(lambda c, name, *a, **k: blank(c, name))  # weights come from the checkpoint
        tl = torch.load; torch.load = lambda *a, **k: tl(*a, **{**k, "weights_only": True})
        sys.path.insert(0, UP + "/AlignScore/src"); sys.modules["transformers"].__dict__["AdamW"] = torch.optim.AdamW; from alignscore.inference import Inferencer
        import alignscore.inference as ai; load = ai.BERTAlignModel.load_from_checkpoint      # recent Lightning refuses this call on an instance
        ai.BERTAlignModel.load_from_checkpoint = staticmethod(lambda **k: load(**k))
        m = Inferencer(hf_hub_download(cfg["model"], cfg["checkpoint"], revision=cfg["revision"]), model="FacebookAI/roberta-large", batch_size=4, device="cpu", verbose=False)
        m.nlg_eval_mode = "nli_sp"
        return [m.inference_per_example(c, x) for c, x in zip(ctx, sent)]
    if KEY == "hhem":
        m = transformers.AutoModelForSequenceClassification.from_pretrained(cfg["model"], trust_remote_code=True)
        out = []
        with torch.no_grad():
            for c, x in zip(ctx, sent): out += m.predict([(c, x)]).tolist()
        return out
    if KEY == "lettucedetect_large":
        import re
        from lettucedetect.models.inference import HallucinationDetector
        m = HallucinationDetector(method="transformer", model_path=cfg["model"])
        out = []
        for c, x in zip(ctx, sent):
            q, p = None, [c]
            if c.startswith("Question: "):
                q, b = c.split("\n\n", 1); q = q[10:]; p = [y.strip() for y in re.split(r"(?im)^\s*passage\s+\d+\s*:\s*", b) if y.strip()]
            r = m.predict(context=p, question=q, answer=x, output_format="tokens")
            out.append(1 - max((t["prob"] for t in r), default=0.))
        return out
t = time.time(); up = run()
s = s.assign(upstream=[1 - float(v) for v in up], released=s["score_" + KEY])
s["diff"] = (s.upstream - s.released).abs()
s[["eval_set", "task", "example_id", "released", "upstream", "diff"]].to_csv(OUT, index=False)
print(KEY, "n", len(s), "median", round(s["diff"].median(), 6), "p90", round(s["diff"].quantile(.9), 5), "max", round(s["diff"].max(), 5), ">0.01:", int((s["diff"] > .01).sum()), "rank corr", round(s.upstream.corr(s.released, method="spearman"), 5), round(time.time() - t), "s", flush=True)
print(s.sort_values("diff").tail(6)[["eval_set", "task", "released", "upstream", "diff"]].to_string(), flush=True)
