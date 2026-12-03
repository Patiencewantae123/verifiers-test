// Service worker: the toolbar button opens the side panel, and the right-click menu sends text to it.
const MENU = { answer: "gc-answer", source: "gc-source", page: "gc-page" };
/** Longest page text taken as a source (characters); longer pages are cut and the user is told. */
export const MAX_PAGE_CHARS = 200000;

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.removeAll(() => {
    chrome.contextMenus.create({ id: MENU.answer, title: "Check selection as the answer", contexts: ["selection"] });
    chrome.contextMenus.create({ id: MENU.source, title: "Add selection to the source", contexts: ["selection"] });
    chrome.contextMenus.create({ id: MENU.page, title: "Use this page as the source", contexts: ["page"] });
  });
});

chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: true }).catch((error) => console.error(error));

chrome.contextMenus.onClicked.addListener((info, tab) => {
  // Open the panel before any await: sidePanel.open() only works while the click counts as a user gesture.
  if (tab?.windowId !== undefined) chrome.sidePanel.open({ windowId: tab.windowId }).catch(() => {});
  handleMenu(info, tab).catch((error) => notify(`Could not use that text: ${error.message}`));
});

async function handleMenu(info, tab) {
  const selection = (info.selectionText || "").trim();
  if (info.menuItemId === MENU.answer && selection) {
    await chrome.storage.local.set({ answer: selection });
    await notify("Answer taken from the page. Press “Check answer”.");
  } else if (info.menuItemId === MENU.source && selection) {
    const { source = "" } = await chrome.storage.local.get("source");
    await chrome.storage.local.set({ source: source.trim() ? `${source.trim()}\n${selection}` : selection });
    await notify("Selection added to the source.");
  } else if (info.menuItemId === MENU.page && tab?.id !== undefined) {
    let text = await pageText(tab.id);
    if (!text) {
      await notify("This page has no readable text, or the browser does not let extensions read it.");
      return;
    }
    const cut = text.length > MAX_PAGE_CHARS;
    if (cut) text = text.slice(0, MAX_PAGE_CHARS);
    await chrome.storage.local.set({ source: text });
    await notify(cut ? `Page text used as the source (cut to the first ${MAX_PAGE_CHARS.toLocaleString()} characters).`
      : "Page text used as the source.");
  }
}

async function pageText(tabId) {
  try {
    const [frame] = await chrome.scripting.executeScript({
      target: { tabId },
      func: () => (document.body ? document.body.innerText : ""),
    });
    return (frame?.result || "").trim();
  } catch {
    return ""; // browser pages, the extension gallery and similar pages cannot be read
  }
}

function notify(text) {
  return chrome.storage.local.set({ notice: { text, at: Date.now() } });
}
