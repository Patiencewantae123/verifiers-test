# GroundCheck

GroundCheck is a browser extension that checks each sentence of an AI-generated answer against its source text
and flags the sentences the source does not support. It runs entirely on the user's device and works in Chrome
and Microsoft Edge (Manifest V3).

![GroundCheck results in the side panel](store/screenshots/2-results.png)

## What it does

![How GroundCheck works: source and answer, split, language model and rule hints, verdict](store/functionality/1-how-it-works.png)

1. **Gets the text.** The user pastes a source and an answer into the side panel, or sends them from a page
   with the right-click menu ("Check selection as the answer", "Add selection to the source", "Use this page as
   the source").
2. **Splits it.** The answer is split into sentences. Line breaks end a sentence; abbreviations, initials and
   list markers do not. The source is split into chunks of at most 220 words, so each chunk and a sentence fit
   the model's 512-token input.
3. **Scores each sentence.** A small NLI model ([`cross-encoder/nli-deberta-v3-xsmall`][model], 8-bit ONNX,
   about 87 MB) scores every chunk–sentence pair. The sentence's *unsupported score* is 1 − the highest
   P(entailment) over the chunks.
4. **Adds rule hints.** Numbers and capitalised names in the sentence that do not occur in the source are
   flagged as hints.
5. **Gives a verdict.**
   - **Unsupported:** the score is at or above the threshold (0.50 by default).
   - **Check:** a hint fired, or the score is within 30% of the threshold.
   - **Supported:** otherwise.

   Each result shows the closest chunk of the source. Moving the threshold slider re-labels the last check
   without running the model again.

The model runs with [Transformers.js][tjs] 4.3.2 and ONNX Runtime Web (WebAssembly, CPU) in a Web Worker, so the
panel stays responsive and **Stop** ends a check at once. The model is pinned to an exact commit of
[`Xenova/nli-deberta-v3-xsmall`][xenova], downloaded once on first use and cached by the browser.

### The language model

![The AI inside: a source part and a sentence are tokenized, read together by DeBERTa-v3 xsmall, and turned into entailment, neutral and contradiction probabilities](store/functionality/2-ai-inside.png)

The check is *natural language inference* (NLI). The model reads a source part (the premise) and one answer
sentence (the hypothesis) together, as `[CLS] source part [SEP] sentence [SEP]`. It returns three scores, and a
softmax turns them into probabilities that the source **entails**, is **neutral** to, or **contradicts** the
sentence. GroundCheck uses only P(entailment).

- **Model:** DeBERTa-v3 xsmall, with 12 layers, 6 attention heads, width 384 and about 70 M parameters (48 M of
  them in the 128,100-token vocabulary's embeddings).
- **Training:** fine-tuned with the Sentence-Transformers CrossEncoder on SNLI and MultiNLI (about 940,000
  labelled sentence pairs).
- **What the picture shows:** the probabilities are this model's real outputs on the built-in example. They
  come from the extension's own browser build (8-bit) and are recorded by `scripts/feature-images.mjs`:

| Example sentence | Entailment | Neutral | Contradiction | Unsupported score |
| --- | ---: | ---: | ---: | ---: |
| “The Eiffel Tower stands on the Champ de Mars in Paris.” | 99.0% | 0.9% | <0.1% | 0.01 |
| “The tower is 300 metres tall.” (the source says 330) | 0.1% | 10.7% | 89.2% | 1.00 |

## Using it

![Right-click on a page to send the selection or the whole page to the side panel](store/functionality/3-right-click.png)

![What each part of a result means: threshold, summary, verdict, score and hints, closest part of the source, copy report](store/functionality/4-reading-results.png)

## Accuracy and limits

- **Flags are prompts to check, not proof.** The default model is small and was chosen to run in a browser.
  In the accompanying study, the larger model of the same family (`cross-encoder/nli-deberta-v3-base`) ranked
  last of 27 verifiers, so expect missed errors and false alarms. Errors that reuse the source's words but change
  their meaning are the hardest to catch. False alarms happen even on near-copies. For example, “The tower is 330
  metres tall.” is almost word for word in the example source, yet it gets only 22% entailment (78% neutral).
  It would be flagged as unsupported.
- **The threshold is not tuned.** The study found that thresholds tuned on one dataset transfer reasonably,
  but the best verifier differs by domain. For serious use, tune the threshold on a few labelled examples from
  your own work.
- **English only.** The model was trained on English NLI data.
- **Speed.** After the first download, the built-in example (5 sentences, short source) took about 10 seconds on
  a laptop CPU, including loading the cached model. Time grows with sentences × source chunks; a source over 20,000 words triggers a warning.

## Privacy

![Private by design: text stays in the browser; only the model files are downloaded, once](store/functionality/5-privacy.png)

Text never leaves the device. The only network requests are the one-time model download from Hugging Face.
There is no account, analytics or tracking. See [PRIVACY.md](PRIVACY.md).

## Install

- **From the store:** _(after publication)_ the Chrome Web Store and Edge Add-ons pages.
- **From a release ZIP:** unzip `groundcheck-1.0.0.zip`, open `chrome://extensions` (or `edge://extensions`),
  turn on **Developer mode**, click **Load unpacked**, and choose the unzipped folder.

## Development

Requires Node.js 22.2 or later. Python with Pillow is needed only to redraw the icons.

```sh
npm install         # test tools only (playwright-core); the extension has no runtime npm dependencies
npm run vendor      # download Transformers.js + ONNX Runtime Web into extension/lib/ (integrity-checked)
npm test            # unit tests and release checks (node:test)
npm run build       # checks, then release/groundcheck-<version>.zip (+ .sha256)
npm run test:e2e    # loads the extension into Edge and runs the example with the real model
npm run images      # redraws the store screenshots and the explanatory pictures from the real extension
```

During development, load `extension/` itself as an unpacked extension (after `npm run vendor`).

| Path | Contents |
| --- | --- |
| `extension/manifest.json` | Manifest V3: side panel, service worker, permissions, icons |
| `extension/panel.html`, `panel.css`, `panel.js` | Side panel interface |
| `extension/background.js` | Toolbar button and right-click menu |
| `extension/src/core.js` | Sentence splitting, chunking, rule hints, verdicts, report (pure functions, unit-tested) |
| `extension/src/worker.js`, `model.js` | Model loading and scoring in a Web Worker; the pinned model |
| `extension/src/example.js` | The built-in example (two correct sentences, three planted errors) |
| `extension/lib/` | Third-party browser files, written by `npm run vendor` (not committed) |
| `vendor.lock.json` | Exact versions, npm integrity hashes and file SHA-256s of `lib/` |
| `scripts/` | `vendor.mjs`, `build.mjs` (checks + deterministic ZIP), `store-assets.mjs` (screenshots, promo tiles), `feature-images.mjs` (explanatory pictures), `make_icons.py` |
| `tests/` | Unit tests; `tests/e2e/smoke.mjs` for the browser test |
| `store/` | Store listing text, screenshots, promo tiles, and `functionality/` (the explanatory pictures) |

### What the checks enforce

`npm run check` (also run by `npm test` and `npm run build`) fails if any of these is true:

- The manifest is not Manifest V3, its version differs from `package.json`, or its name or summary is over
  the store's length limits.
- The permissions differ from those justified in [store/listing.md](store/listing.md), or there are host
  permissions.
- The content security policy allows remote code or `eval`.
- Any file the manifest names is missing, or an icon has the wrong size.
- A page or script loads remote code, uses `eval` or `new Function`, or assigns `innerHTML`.
- A file in `lib/` differs from `vendor.lock.json`, or is not listed there.

## Submitting to the stores

Both stores take the same file, `release/groundcheck-<version>.zip`. Every text and image to enter is in
[store/listing.md](store/listing.md).

### 1. Before you submit

1. **Build and test the package:**

   ```sh
   npm ci
   npm run release     # vendor, unit tests, release checks, then release/groundcheck-1.0.0.zip
   npm run test:e2e    # runs the example with the real model in Edge
   ```

   Upload only the ZIP, which has `manifest.json` at its top level. Do not upload the `extension/` folder or
   the repository.
2. **Put the privacy policy online.** Both stores ask for a public link to [PRIVACY.md](PRIVACY.md).
   - If the repository is public, use the GitHub page:
     `https://github.com/Patiencewantae123/verifiers-test/blob/<branch>/groundcheck/PRIVACY.md`.
   - If the repository stays private, publish the same text somewhere public, such as a GitHub Gist or GitHub
     Pages, and use that link.
3. **Check the support contact.** PRIVACY.md and the store listings point to the repository's Issues page,
   which also needs a public repository. Change it if you use another contact.
4. **Licence (optional).** The stores do not require one; see [Licence](#licence).

### 2. Chrome Web Store

1. **Register (once).**
   - Open the [Chrome Web Store Developer Dashboard](https://chrome.google.com/webstore/devconsole) and sign
     in with a Google account that has 2-step verification turned on.
   - Accept the developer agreement and pay the one-time US$5 registration fee.
   - The developer email cannot be changed later, so consider an address used only for publishing.
   - A new publisher can have at most two published extensions.
2. **Add the item.** Click **Add new item** → **Choose file** → `release/groundcheck-1.0.0.zip` → **Upload**.
3. **Store listing tab.** Enter the description, category and language, then add the 128 px icon, the five
   screenshots in the listed order, the small promo tile and the marquee.
4. **Privacy tab.**
   - The single purpose, and one justification per permission.
   - **Are you using remote code?** No.
   - **Data usage:** tick **Website content** only, and tick the three certifications. Text handled only on
     the device still counts as handled, under Chrome's User Data FAQ.
   - The privacy policy link.
5. **Distribution tab.** Free, all regions, **Public**. To share it by link only at first, choose
   **Unlisted** instead.
6. **Test instructions tab.** Paste the reviewer steps from store/listing.md.
7. **Submit for review.**
   - The confirmation dialog has a box for publishing automatically after review. Untick it if you want to
     choose the release moment: after approval you have 30 days to publish, after which the submission goes
     back to draft.
   - The result arrives by email and in the item's status in the dashboard.

### 3. Microsoft Edge Add-ons

1. **Register (once, free).** Sign in to [Partner Center](https://partner.microsoft.com/dashboard/microsoftedge)
   with a Microsoft account, or a personal GitHub account, and complete the Microsoft Edge program
   registration. There is no fee.
2. **Add the extension.** Click **Create new extension** and upload the same ZIP.
3. **Availability.** Visibility **Public** (or **Hidden** to share by link only), all markets.
4. **Properties.** Category **Productivity**, plus the website and support contact from store/listing.md.
5. **Privacy.** The same answers as on Chrome's Privacy tab.
6. **Store listings → English.** The name and short description come from the manifest. Add:
   - the description (Edge needs 250–10,000 characters; this one has about 1,460);
   - the store logo, `store/promo/edge-logo-300.png`;
   - both promo tiles;
   - up to 6 screenshots;
   - the search terms.
7. **Publish.** Paste the reviewer steps into **Notes for certification** and submit. Certification can take
   up to seven business days.

### 4. Releasing an update

1. Raise `version` in both `package.json` and `extension/manifest.json`, and add a [CHANGELOG](CHANGELOG.md)
   entry.
2. Run `npm run release`, then `npm run test:e2e`. If the interface or the model changed, also run
   `npm run images` to redraw the pictures; it loads the real extension into Edge.
3. Upload the new ZIP to the existing item in each dashboard and submit again. Every update is reviewed.

## Updating Transformers.js or the model

- **Transformers.js:** set the new version, tarball and integrity in `vendor.lock.json` (from
  `npm view @huggingface/transformers@<v> dist`). Pin the `onnxruntime-web` version that release depends on,
  remove the old `sha256` values, run `npm run vendor -- --record`, then `npm test` and `npm run test:e2e`.
- **Model:** change `extension/src/model.js` to another ONNX NLI cross-encoder with an "entailment" label, at
  a pinned revision. Evaluate it on held-out labelled data before making it the default, and update the size
  in the panel text, `PRIVACY.md` and the store listing.

## Licence

GroundCheck's own code has no licence yet, so all rights are reserved until one is added. Bundled and
downloaded third-party components keep their own licences; see
[extension/THIRD_PARTY_NOTICES.txt](extension/THIRD_PARTY_NOTICES.txt).

[model]: https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall
[xenova]: https://huggingface.co/Xenova/nli-deberta-v3-xsmall
[tjs]: https://github.com/huggingface/transformers.js
