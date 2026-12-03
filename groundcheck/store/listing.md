# Store listing: GroundCheck 1.0.0

Copy these fields into the Chrome Web Store Developer Dashboard (and the Microsoft Edge Add-ons Partner
Center, which asks for the same things). The package to upload is `release/groundcheck-1.0.0.zip`, made by
`npm run build`.

## Package and images

| Field | Value |
| --- | --- |
| Package | `release/groundcheck-1.0.0.zip` (check it against `release/groundcheck-1.0.0.zip.sha256`) |
| Store icon (128 × 128) | `extension/icons/128.png` |
| Screenshots (1280 × 800, at most 5, in this order) | 1. `store/screenshots/2-results.png` (the real panel with results)<br>2. `store/functionality/1-how-it-works.png`<br>3. `store/functionality/3-right-click.png`<br>4. `store/functionality/2-ai-inside.png`<br>5. `store/functionality/5-privacy.png` |
| Other images (for the README or a store that takes more) | `store/screenshots/1-check.png`, `3-dark.png`, `store/functionality/4-reading-results.png` |
| Small promo tile (440 × 280) | `store/promo/small-tile.png` |
| Marquee promo tile (1400 × 560, optional) | `store/promo/marquee.png` |

## Store listing tab

**Name** (from the manifest): GroundCheck – check AI answers against sources

**Summary** (from the manifest, 121 of 132 characters):
Checks each sentence of an AI answer against its source, on your device, and flags sentences the source does not support.

**Category:** Productivity → Tools

**Language:** English

**Description:**

```text
AI assistants write fluent answers, but some sentences say things their sources never said. GroundCheck shows you which ones.

Paste the source (the passages or page the answer should be based on) and the answer. GroundCheck checks every sentence and marks it:
• Supported: the source backs it up.
• Check: worth a second look. A number or name is missing from the source, or the score is close to the limit.
• Unsupported: the source does not support it.
For each sentence you can open the closest part of the source.

Works where you read
• Right-click a selection: "Check selection as the answer" or "Add selection to the source".
• Right-click a page: "Use this page as the source".
• Results stay in the side panel while you browse.

Private by design
• Everything runs on your device with a small language model (DeBERTa-v3, about 90 MB, downloaded once from Hugging Face and then cached).
• Your text is never sent anywhere. No account, no tracking, no ads.

Good to know
• A flag is a prompt to check, not proof of an error. A small model misses some errors (especially ones that reuse the source's words but change the meaning), and some flags are false alarms.
• You can make it stricter or more lenient with the threshold slider.
• English text works best.

GroundCheck applies the sentence-level verification approach studied in "Cross-Dataset Evaluation of Open Verifiers for Sentence-Level Hallucination Detection in Retrieval-Augmented Generation".
```

## Privacy practices tab

**Single purpose:**
GroundCheck checks whether the sentences of an AI-generated answer are supported by a source text that the
user provides, and shows the result in the side panel.

**Permission justifications:**

| Permission | Justification |
| --- | --- |
| `sidePanel` | GroundCheck's interface is a side panel, so results stay visible while the user reads the page they are checking. |
| `contextMenus` | Adds three right-click commands that send selected text or the page text to the side panel as the answer or the source. |
| `storage` | Keeps the user's source, answer and threshold on the device, so they survive closing the panel. Nothing is synced or sent. |
| `activeTab` | Gives temporary access to the current tab only when the user chooses "Use this page as the source". |
| `scripting` | Runs one function in that tab to read its visible text (`document.body.innerText`), only after that right-click command. |

**Are you using remote code?** No. All JavaScript and WebAssembly is in the package (Transformers.js 4.3.2 and
ONNX Runtime Web, listed in `vendor.lock.json`). On first use the extension downloads model weights, a data
file, from huggingface.co at a pinned commit. It does not download or run code.

**Data usage:** GroundCheck does not collect or transmit user data. The text the user enters is processed and
stored only on their device. Leave every data type unticked, and tick the three certifications: no selling, no
use unrelated to the single purpose, no use for creditworthiness or lending.

**Privacy policy URL:** a public link to [`PRIVACY.md`](../PRIVACY.md), for example
`https://github.com/Patiencewantae123/verifiers-test/blob/<branch>/groundcheck/PRIVACY.md`. The repository
must be public for reviewers to open it.

## Test instructions for the reviewer

```text
1. Click the GroundCheck toolbar button. The side panel opens.
2. Click "Try an example", then "Check answer".
   The first check downloads the model (about 90 MB, about 1–2 minutes) and then shows 5 results:
   2 Supported and 3 Unsupported.
3. Optional: select text on any web page, right-click, and choose "Check selection as the answer".
No account or login is needed.
```

## Distribution tab

Visibility: Public. Regions: all. Price: free (no in-app purchases).
