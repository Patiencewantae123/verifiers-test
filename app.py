"""Stage 1 interface: view results, browse sentences, and correct labels (blind human audit).

Run it from the project folder:

    py -m streamlit run app.py
"""
import html
import json
import re
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))  # works without `pip install -e .`

from ragverifier.audit import (  # noqa: E402
    CONTEXT_CHOICES,
    TYPE_HELP,
    VERDICTS,
    AnswerLookup,
    annotation_path,
    annotator_slug,
    inter_annotator,
    load_annotations,
    load_items,
    presentation_order,
    save_annotation,
    summarize,
)
from ragverifier.schema import ERROR_TYPES, display_label, trained_on_ragtruth  # noqa: E402

RESULTS = ROOT / "results"
DATA = ROOT / "data"
AUDIT_DIR = ROOT / "audit" / "annotations"  # one CSV per annotator
AUDIT_SAMPLE = ROOT / "audit" / "sample_200.csv"  # fixed stratified sample (scripts/04_audit_sample.py)
SET_NAMES = {
    "ragtruth_test": "RAGTruth test", "halu_eval": "HaluEval (output-level labels)",
    "halu_eval_single": "HaluEval one-sentence outputs", "faithbench": "FaithBench",
    "llm_aggrefact": "LLM-AggreFact", "ragtruth_validation": "RAGTruth validation",
}
MARK = "background: rgba(235, 161, 0, 0.32); color: inherit; padding: 0 2px; border-radius: 3px;"
WORD_MARK = "background: rgba(42, 120, 214, 0.22); color: inherit; border-radius: 2px;"

st.set_page_config(page_title="RAG sentence verifier", page_icon=":mag:", layout="wide")


# ---------------------------------------------------------------- data access

def list_runs() -> list[Path]:
    return sorted((p for p in RESULTS.glob("01_diagnose_*") if (p / "metrics.json").exists()), reverse=True)


def run_label(run: Path) -> str:
    done = (run / "stage1_table.md").exists()
    return f"{run.name}  ({'complete' if done else 'in progress'})"


@st.cache_data(show_spinner=False)
def read_json(path: str, _mtime: float) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_json(path: Path) -> dict:
    return read_json(str(path), path.stat().st_mtime)


@st.cache_data(show_spinner=False)
def read_csv(path: str, _mtime: float) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False)


@st.cache_resource(show_spinner="Loading the datasets...")
def lookup() -> AnswerLookup:
    return AnswerLookup(DATA)


def verifier_label(result: dict, name: str) -> str:
    info = result.get("verifiers", {}).get(name, {})
    return display_label(info, name) + (" †" if trained_on_ragtruth(info) else "")


def prediction_files(run: Path) -> dict[tuple[str, str], Path]:
    from ragverifier.robustness import _dataset_of

    files = {}
    for path in run.glob("predictions_*.csv"):
        parsed = _dataset_of(path.stem)
        if parsed:
            files[parsed] = path
    return files


# ---------------------------------------------------------------- rendering helpers

def text_block(text: str) -> str:
    return f'<div style="white-space: pre-wrap; line-height: 1.55; font-size: 0.93rem">{text}</div>'


def marked_answer(text: str, start: int, end: int) -> str:
    return text_block(html.escape(text[:start]) + f'<mark style="{MARK}">' + html.escape(text[start:end])
                      + "</mark>" + html.escape(text[end:]))


def evidence_html(evidence: str, sentence: str, highlight: bool) -> str:
    if not highlight:
        return text_block(html.escape(evidence))
    from ragverifier.taxonomy import _content_terms

    terms = _content_terms(sentence)
    pieces = re.split(r"([A-Za-z]{3,})", evidence)
    out = []
    for index, piece in enumerate(pieces):
        escaped = html.escape(piece)
        out.append(f'<mark style="{WORD_MARK}">{escaped}</mark>' if index % 2 and piece.casefold() in terms
                   else escaped)
    return text_block("".join(out))


def show_example(example_id: str, sentence: str, evidence: str | None = None, highlight: bool = False) -> None:
    found = lookup().answer(example_id)
    evidence = evidence or lookup().evidence(example_id) or "(evidence not found in data/)"
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Evidence**")
        with st.container(height=430, border=True):
            st.markdown(evidence_html(evidence, sentence, highlight), unsafe_allow_html=True)
    with right:
        st.markdown("**Whole answer** (the sentence to judge is marked)")
        with st.container(height=430, border=True):
            if found:
                st.markdown(marked_answer(found[0], found[1], found[2]), unsafe_allow_html=True)
            else:
                st.markdown(text_block(f'<mark style="{MARK}">{html.escape(sentence)}</mark>'),
                            unsafe_allow_html=True)


# ---------------------------------------------------------------- views

def results_view(run: Path) -> None:
    result = load_json(run / "metrics.json")
    st.header("Results")
    st.caption(f"Run `{run.name}` · sample: {result.get('sample', 'n/a')} · error-type tagger: "
               f"{result.get('tagger', {}).get('status', 'n/a')}")

    rows = []
    for name, entry in result.get("datasets", {}).items():
        if entry.get("status") != "OK":
            rows.append({"Set": SET_NAMES.get(name, name), "Status": entry.get("status", ""),
                         "Note": entry.get("reason", "")[:120]})
            continue
        rows.append({"Set": SET_NAMES.get(name, name), "Status": "OK",
                     "Sampled sentences": entry["sentences"], "Unsupported (sampled)": entry["unsupported"],
                     "Sentences (full set)": entry.get("full_sentences"),
                     "Unsupported (full set)": entry.get("full_unsupported")})
    st.subheader("Evaluation sets")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.subheader("Verifier scores")
    robustness = run / "robustness.json"
    if robustness.exists():
        analysis = load_json(robustness)
        sets = [d for d in SET_NAMES if d in analysis["intervals"]]
        tabs = st.tabs([SET_NAMES[d] for d in sets])
        for tab, dataset in zip(tabs, sets):
            block = analysis["intervals"][dataset]
            with tab:
                st.caption(f"{block['unsupported']} unsupported + {block['supported']} supported sentences. "
                           "Tied = not significantly below the best verifier not trained on RAGTruth "
                           "(paired bootstrap, Holm-corrected). † trained on RAGTruth.")
                table = pd.DataFrame([{
                    "Verifier": analysis["labels"].get(name, name)
                    + (" †" if trained_on_ragtruth(result.get("verifiers", {}).get(name, {})) else ""),
                    "AUROC": round(row["auroc"], 3),
                    "AUROC 95% CI": f"{row['auroc_ci'][0]:.2f} – {row['auroc_ci'][1]:.2f}",
                    "Tied with best": {True: "yes", False: "no", None: "—"}[row.get("tied_with_best_auroc_fair")],
                    "Balanced accuracy": round(row["balanced_accuracy"], 3),
                    "BA 95% CI": f"{row['balanced_accuracy_ci'][0]:.2f} – {row['balanced_accuracy_ci'][1]:.2f}",
                } for name, row in block["rows"].items()])
                st.dataframe(table, hide_index=True, width="stretch")
    else:
        metrics = result.get("metrics", {})
        table = pd.DataFrame([{"Verifier": verifier_label(result, name), "Set": SET_NAMES.get(d, d),
                               "AUROC": entry.get("auroc"), "Balanced accuracy": entry.get("balanced_accuracy"),
                               "Sentences/s": entry.get("sentences_per_second")}
                              for name, sets in metrics.items() for d, entry in sets.items()])
        if not table.empty:
            st.dataframe(table, hide_index=True, width="stretch")
        if st.button("Compute 95% intervals and significance tests (about a minute)"):
            from ragverifier.robustness import analyse, write_charts, write_report

            with st.spinner("Bootstrapping..."):
                analysis = analyse(run)
                robustness.write_text(json.dumps(analysis, indent=2, ensure_ascii=False), encoding="utf-8")
                write_report(analysis, run / "robustness.md")
                write_charts(analysis, result, run)
            st.rerun()

    skipped = {name: s for name, s in result.get("status", {}).items() if s.get("status") != "OK"}
    if skipped:
        with st.expander(f"Verifiers not run ({len(skipped)})"):
            for name, status in skipped.items():
                st.markdown(f"- **{verifier_label(result, name)}**: {status['status']} "
                            f"{status.get('reason') or status.get('error') or ''}")

    charts = sorted(run.glob("chart_*.png"))
    if charts:
        st.subheader("Charts")
        tabs = st.tabs([c.stem.removeprefix("chart_").replace("_", " ").capitalize() for c in charts])
        for tab, chart in zip(tabs, charts):
            with tab:
                st.image(str(chart), width="stretch")


def sentences_view(run: Path) -> None:
    result = load_json(run / "metrics.json")
    files = prediction_files(run)
    st.header("Sentences")
    if not files:
        st.info("This run has no prediction files yet.")
        return
    sets = [d for d in SET_NAMES if any(key[1] == d for key in files)]
    top = st.columns([2, 3, 3])
    dataset = top[0].selectbox("Set", sets, format_func=lambda d: SET_NAMES.get(d, d))
    verifiers = sorted((v for v, d in files if d == dataset), key=lambda v: verifier_label(result, v))
    verifier = top[1].selectbox("Verifier", verifiers, format_func=lambda v: verifier_label(result, v))
    view = top[2].radio("Show", ["Missed hallucinations", "False alarms", "Correct", "All"], horizontal=True)

    frame = read_csv(str(files[(verifier, dataset)]), files[(verifier, dataset)].stat().st_mtime)
    unsupported = frame["supported"].astype(str) != "True"
    flagged = frame["predicted_unsupported"].astype(str) == "True"
    keep = {"Missed hallucinations": unsupported & ~flagged, "False alarms": ~unsupported & flagged,
            "Correct": unsupported == flagged, "All": unsupported | ~unsupported}[view]
    shown = frame[keep].sort_values("unsupported_score", ascending=view != "Missed hallucinations")
    metrics = result.get("metrics", {}).get(verifier, {}).get(dataset, {})
    st.caption(f"{int(keep.sum())} of {len(frame)} sentences · threshold "
               f"{metrics.get('threshold', float('nan')):.3f} (tuned on RAGTruth validation) · "
               "score = how strongly the verifier thinks the sentence is unsupported. Click a row to see it.")
    table = pd.DataFrame({
        "Sentence": shown["sentence"],
        "Label": ["unsupported" if u else "supported" for u in (shown["supported"].astype(str) != "True")],
        "Score": shown["unsupported_score"].round(3),
        "Flagged": shown["predicted_unsupported"].astype(str) == "True",
        "Error type": shown["error_type"],
    })
    event = st.dataframe(table, hide_index=True, width="stretch", height=320,
                         on_select="rerun", selection_mode="single-row")
    if event.selection.rows:
        row = shown.iloc[event.selection.rows[0]]
        st.markdown(f"**Sentence** · label: {table.iloc[event.selection.rows[0]]['Label']} · "
                    f"score {row['unsupported_score']:.3f}")
        show_example(row["example_id"], row["sentence"],
                     highlight=st.toggle("Highlight the sentence's words in the evidence", value=False))


def audit_view(run: Path) -> None:
    st.header("Correct labels (blind audit)")
    audit_sources = ([AUDIT_SAMPLE] if AUDIT_SAMPLE.exists() else []) + [
        r / "tagger_audit_200.csv" for r in list_runs() if (r / "tagger_audit_200.csv").exists()]
    if not audit_sources:
        st.info("No audit sample yet: run `py scripts/04_audit_sample.py`.")
        return
    source = st.sidebar.selectbox(
        "Audit sample", audit_sources,
        format_func=lambda p: "Stratified sample (audit/sample_200.csv)" if p == AUDIT_SAMPLE
        else f"Sample from run {p.parent.name}")
    annotator = st.sidebar.text_input("Your name (annotator)", key="annotator").strip()
    with st.expander("How to label", expanded=not annotator):
        st.markdown(
            "Judge each marked sentence **only against the evidence** on the left (which includes the "
            "question or dialogue history), not against your own knowledge.\n\n"
            "1. **Supported?** It is supported only if the evidence backs every claim in the sentence. "
            "Choose *Supported* when the dataset's 'unsupported' label looks wrong.\n"
            "2. **Main error type** (only for unsupported sentences): pick the single main reason.\n"
            + "".join(f"   - **{k.replace('_', ' ').title()}**: {v}\n" for k, v in TYPE_HELP.items())
            + "3. **Context**: can the sentence be judged by itself, or do you need the answer's earlier "
            "sentences, for example to know who *he* or *it* refers to?\n\n"
            "The tagger's label is hidden on purpose, so your labels are independent. Items appear in "
            "an order fixed for your name. Answers save to `audit/annotations/<your name>.csv` as you go.")
    if not annotator:
        st.warning("Enter your name in the sidebar to start.")
        return
    try:
        path = annotation_path(AUDIT_DIR, annotator)
    except ValueError as error:
        st.error(str(error))
        return

    items = load_items(source)
    order = presentation_order(annotator, len(items))
    answers = load_annotations(path)
    done = sum(item["example_id"] in answers for item in items)
    st.sidebar.progress(done / len(items), text=f"{done} of {len(items)} labelled")

    key = f"audit_position::{annotator_slug(annotator)}::{source}"
    if key not in st.session_state:
        first_open = next((p for p, i in enumerate(order) if items[i]["example_id"] not in answers), 0)
        st.session_state[key] = first_open
    nav = st.columns([1, 1, 2, 3])
    if nav[0].button("← Previous", disabled=st.session_state[key] == 0):
        st.session_state[key] -= 1
    if nav[1].button("Next →", disabled=st.session_state[key] >= len(items) - 1):
        st.session_state[key] += 1
    if nav[2].button("Next unlabelled", disabled=done == len(items)):
        start = st.session_state[key]
        ahead = [p for p in list(range(start + 1, len(items))) + list(range(0, start + 1))
                 if items[order[p]]["example_id"] not in answers]
        st.session_state[key] = ahead[0] if ahead else start
    position = st.session_state[key]
    item = items[order[position]]
    saved = answers.get(item["example_id"])
    nav[3].markdown(f"**Item {position + 1} of {len(items)}**" + ("  — already labelled" if saved else ""))

    st.markdown("**Sentence to judge**")
    st.markdown(text_block(f'<mark style="{MARK}">{html.escape(item["sentence"])}</mark>'), unsafe_allow_html=True)
    show_example(item["example_id"], item["sentence"], item["context"],
                 highlight=st.toggle("Highlight the sentence's words in the evidence", value=False))

    uid = item["example_id"]
    verdicts = list(VERDICTS)
    verdict = st.radio("1. Is the marked sentence supported by the evidence?", verdicts,
                       format_func=VERDICTS.get, key=f"verdict::{uid}",
                       index=verdicts.index(saved["human_supported"]) if saved else None)
    error_type = ""
    if verdict == "unsupported":
        types = list(ERROR_TYPES)
        previous = saved["human_error_type"] if saved and saved["human_error_type"] in types else None
        error_type = st.radio("2. Main error type", types, key=f"type::{uid}",
                              format_func=lambda t: t.replace("_", " ").title(),
                              captions=[TYPE_HELP[t] for t in types],
                              index=types.index(previous) if previous else None)
    contexts = list(CONTEXT_CHOICES)
    needs_context = st.radio("3. Can it be judged without the answer's earlier sentences?", contexts,
                             format_func=CONTEXT_CHOICES.get, key=f"context::{uid}",
                             index=contexts.index(saved["needs_context"]) if saved and saved.get("needs_context") in contexts else None)
    notes = st.text_input("Notes (optional)", value=saved.get("human_notes", "") if saved else "", key=f"notes::{uid}")
    if st.button("Save and go to next", type="primary"):
        try:
            save_annotation(path, item, {"human_supported": verdict or "", "human_error_type": error_type or "",
                                         "needs_context": needs_context or "", "human_notes": notes}, annotator)
        except ValueError as error:
            st.error(str(error))
        else:
            st.toast("Saved")
            if position < len(items) - 1:
                st.session_state[key] = position + 1
            st.rerun()

    st.divider()
    with st.expander("Audit results (shows the automatic tags: open it only when you have finished)"):
        if not answers:
            st.write("Nothing labelled yet.")
            return
        summary = summarize(items, answers, lookup())
        st.markdown(f"**{summary['labelled']} of {summary['total']} labelled.**")
        group_rows = [{
            "Group": group, "Labelled": g["labelled"],
            "Judged supported (label noise)": None if g["actually_supported"] is None else round(g["actually_supported"], 2),
            "95% CI": "" if g["actually_supported_ci"][0] is None else
                      f"{g['actually_supported_ci'][0]:.2f} – {g['actually_supported_ci'][1]:.2f}",
            "Needs earlier sentences": round(g["needs_context"], 2),
            "Error types": ", ".join(f"{k} {v}" for k, v in sorted(g["types"].items())),
        } for group, g in summary["groups"].items()]
        st.dataframe(pd.DataFrame(group_rows), hide_index=True, width="stretch")
        if "tagger" in summary:
            tagger, rules = summary["tagger"], summary["rules"]
            kappa = "n/a" if tagger["cohen_kappa"] is None else f"{tagger['cohen_kappa']:.2f}"
            st.markdown(f"- **Automatic tag vs your type** (sentences you judged unsupported, n={tagger['n']}): "
                        f"agreement {tagger['agreement']:.2f}, Cohen's kappa {kappa}")
            if rules["fired"]:
                st.markdown(f"- **Rule precision** (rules fired on {rules['fired']}): {rules['precision']:.2f}"
                            f" (95% CI {rules['precision_ci'][0]:.2f} – {rules['precision_ci'][1]:.2f})")
        others = [p for p in sorted(AUDIT_DIR.glob("*.csv")) if p != path]
        if others:
            other = st.selectbox("Compare with another annotator", others, format_func=lambda p: p.stem)
            pair = inter_annotator(answers, load_annotations(other))
            st.json(pair)


# ---------------------------------------------------------------- layout

runs = list_runs()
st.sidebar.title("RAG sentence verifier")
view = st.sidebar.radio("View", ["Results", "Sentences", "Correct labels"])
if not runs:
    st.info("No results yet. Run `py scripts/01_diagnose.py --per-class 200` first.")
    st.stop()
complete = [r for r in runs if (r / "stage1_table.md").exists()]
# Open on a full run: a one-verifier add-on run (such as the CAS run, `--only cas_nli`) is still listed.
complete = [r for r in complete
            if len(json.loads((r / "metrics.json").read_text(encoding="utf-8"))["status"]) > 1] or complete
run =st.sidebar.selectbox("Run", runs, index=runs.index(complete[0]) if complete else 0, format_func=run_label)

if view == "Results":
    results_view(run)
elif view == "Sentences":
    sentences_view(run)
else:
    audit_view(run)
