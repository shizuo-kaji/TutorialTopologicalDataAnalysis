// Choose the language before the page is drawn: the last choice, or else the browser's language.
(function () {
  var saved = null;
  try {
    saved = localStorage.getItem("tda-language");
  } catch (error) {
    // Storage can be unavailable (private mode); fall back to the browser's language.
  }
  var language = saved || (/^ja/.test(navigator.language || "") ? "ja" : "en");
  document.documentElement.dataset.lang = language;
  document.documentElement.lang = language;
})();
