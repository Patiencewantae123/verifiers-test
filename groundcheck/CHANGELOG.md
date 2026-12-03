# Changelog

## 1.0.0 (2026-12-03)

First release for the Chrome Web Store and Edge Add-ons, built from the 0.1.0 prototype
(`GroundCheck_extension.zip`).

### Changed
- Moved the interface from a popup to the **side panel**. A popup closes when you click away, which stopped the
  first model download and any running check.
- Updated **Transformers.js** from 3.8.1 to 4.3.2, with the ONNX Runtime Web build it needs. Both are now
  downloaded by `npm run vendor` at pinned versions with integrity checks, not copied by hand.
- The model now runs in a **Web Worker**: the panel stays responsive, and the new **Stop** button ends a check
  at once.
- The model is **pinned** to an exact Hugging Face commit, so the model repository cannot change GroundCheck's
  behaviour without a new release.
- Removed the `huggingface.co` **host permissions**; the model download does not need them. This removes the
  "read and change your data on huggingface.co" install warning.
- New icons with the 16 px padding the Chrome Web Store asks for, plus a 32 px size.

### Added
- **"Use this page as the source"** on the right-click menu (`activeTab` + `scripting`; the page is read only
  when you choose the command).
- **Try an example**, **Copy report**, word and sentence counts, a download progress bar, and a warning for very
  long sources.
- Moving the threshold re-labels the last check without running the model again.
- Dark mode, visible keyboard focus and screen-reader status messages.
- A privacy policy, third-party notices, a store listing with a step-by-step submission guide, screenshots,
  promo tiles, a 300 px Edge store logo, and five explanatory
  pictures (how it works, the language model with its real outputs, the right-click menu, reading the results,
  privacy) drawn from the real extension by `npm run images`.
- Unit tests, release checks, a deterministic build, an end-to-end browser test and CI.

### Fixed
- A sentence ending in a number was not split from a following sentence starting with a number
  ("…in 1937. 2,180 people…").
- "thirty-five" was read as 30 and 5, so "35" in an answer got a false number hint. Compound number words and
  scales ("35 million") are now read correctly.
- Text without sentence punctuation became one chunk, and the model silently ignored everything after its
  512-token limit. Long passages are now cut into 220-word windows.
- A name such as "Empire State Building" was treated as found when any one of its words ("building") was in
  the source. Now at least half of its words must be found.
- "p.m.", "etc." and similar now end a sentence only when a capital letter follows.
