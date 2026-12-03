# GroundCheck privacy policy

_Last updated: 3 December 2026. Applies to GroundCheck 1.0.0 and later._

GroundCheck is a browser extension that checks the sentences of an AI-generated answer against a source text.
All checking happens on your device.

## What GroundCheck handles

- **Text you give it.** This is the source and the answer you paste into the side panel, or the text you choose
  with the right-click menu ("Check selection as the answer", "Add selection to the source", "Use this page as
  the source").
- **Your settings.** This is the flag threshold.

GroundCheck reads a web page only when you choose one of those right-click commands on it. It never reads pages
in the background.

## Where that data goes

- The text is checked by a language model that runs **inside your browser**. It is **never sent** to the
  developer, to Hugging Face or to anyone else.
- The source, the answer, the threshold and the last status message are saved in the browser's extension
  storage **on your device**, so they are still there when you reopen the panel. **Clear** in the panel
  removes the text. Uninstalling the extension removes everything.
- GroundCheck has no account, no analytics, no advertising, no cookies and no tracking. It does not sell or
  share data.
- GroundCheck's use of this data complies with the
  [Chrome Web Store User Data Policy](https://developer.chrome.com/docs/webstore/program-policies/policies),
  including the Limited Use requirements. The data is used only to check answers against sources.

## Network use

The first time you run a check, GroundCheck downloads the model files (about 90 MB) from the Hugging Face Hub
(`huggingface.co` and its download servers). The browser then keeps them in its cache. These requests contain
no text you entered. Like any web request, they show your IP address and browser details to Hugging Face, whose
own privacy policy applies to them: <https://huggingface.co/privacy>. GroundCheck makes no other network
requests, and all of its program code is included in the extension package.

## Permissions

| Permission | Why GroundCheck needs it |
| --- | --- |
| `sidePanel` | To show GroundCheck in the browser's side panel. |
| `contextMenus` | To add the three right-click commands. |
| `storage` | To keep your text and settings on your device between uses. |
| `activeTab`, `scripting` | To read the text of the current page, only when you choose "Use this page as the source". |

## Changes and contact

If this policy changes, the new version will be published here, with a new date at the top. For questions,
open an issue at <https://github.com/Patiencewantae123/verifiers-test/issues>.
