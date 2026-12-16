// Things every page needs: the header, the language switch, colours and random numbers.

const REPOSITORY = "https://github.com/shizuo-kaji/TutorialTopologicalDataAnalysis";
const COLAB = "https://colab.research.google.com/github/shizuo-kaji/TutorialTopologicalDataAnalysis/blob/master/";

export const PAGES = [
  { file: "points.html", en: "Point clouds", ja: "点群", notebook: "01_PointClouds.ipynb" },
  { file: "images.html", en: "Images", ja: "画像", notebook: "02_Images.ipynb" },
  { file: "series.html", en: "Time series", ja: "時系列", notebook: "04_TimeSeries.ipynb" },
  { file: "distances.html", en: "Distances", ja: "図の間の距離", notebook: "05_DistancesAndStatistics.ipynb" },
  { file: "optimise.html", en: "Optimisation", ja: "最適化", notebook: "08_Optimisation.ipynb" },
];

const redraws = new Set();

/** Register a function to call when the language or the colour scheme changes. */
export function onRedraw(callback) {
  redraws.add(callback);
}

export function language() {
  return document.documentElement.dataset.lang === "ja" ? "ja" : "en";
}

/** Pick the string for the current language. */
export function t(en, ja) {
  return language() === "ja" ? ja : en;
}

function setLanguage(lang) {
  document.documentElement.dataset.lang = lang;
  document.documentElement.lang = lang;
  try {
    localStorage.setItem("tda-language", lang);
  } catch (error) {
    // The choice is simply not remembered.
  }
  for (const button of document.querySelectorAll("[data-set-lang]")) {
    button.setAttribute("aria-pressed", String(button.dataset.setLang === lang));
  }
  localiseOptions();
  redraws.forEach((callback) => callback());
}

/** An <option> cannot hide part of its text, so its label is swapped instead. */
function localiseOptions() {
  for (const option of document.querySelectorAll("option[data-en]")) {
    option.textContent = language() === "ja" ? option.dataset.ja : option.dataset.en;
  }
}

function element(tag, attributes = {}, children = []) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  for (const child of children) node.append(child);
  return node;
}

function bilingual(en, ja) {
  return [element("span", { lang: "en" }, [en]), element("span", { lang: "ja" }, [ja])];
}

/** Build the header and the footer, and wire up the language switch. */
export function initPage() {
  const current = location.pathname.split("/").pop() || "index.html";
  const page = PAGES.find((p) => p.file === current);

  const nav = element("nav", { "aria-label": "Pages" });
  PAGES.forEach((p, i) => {
    const link = element("a", { href: p.file }, [`${i + 1}. `, ...bilingual(p.en, p.ja)]);
    if (p === page) link.setAttribute("aria-current", "page");
    nav.append(link);
  });
  const switcher = element("div", { class: "language" }, [
    element("button", { type: "button", "data-set-lang": "en" }, ["English"]),
    element("button", { type: "button", "data-set-lang": "ja" }, ["日本語"]),
  ]);
  const header = element("header", { class: "site" }, [
    element("a", { class: "home", href: "./" }, bilingual("TDA in the browser", "ブラウザで試す TDA")),
    nav,
    switcher,
  ]);
  document.body.prepend(header);

  const footer = element("footer", { class: "site" });
  if (page) {
    footer.append(
      element("p", {}, [
        ...bilingual("The same in Python: ", "Python で同じことをする: "),
        element("a", { href: COLAB + page.notebook }, [page.notebook.replace(".ipynb", "")]),
        ...bilingual(" (opens in Colab).", "（Colab で開きます）．"),
      ]),
    );
  }
  footer.append(
    element("p", {}, [
      ...bilingual("Part of the ", ""),
      element("a", { href: REPOSITORY }, ["Tutorial on Topological Data Analysis"]),
      ...bilingual(
        " by Shizuo Kaji. Everything is computed in your browser.",
        "（鍛冶 静雄）の一部です．計算はすべてブラウザの中で行われます．",
      ),
    ]),
  );
  document.body.append(footer);

  for (const button of switcher.querySelectorAll("button")) {
    button.addEventListener("click", () => setLanguage(button.dataset.setLang));
    button.setAttribute("aria-pressed", String(button.dataset.setLang === language()));
  }
  localiseOptions();
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    redraws.forEach((callback) => callback());
  });
}

/** Value of a CSS custom property such as "--h0". */
export function colour(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

let probe = null;

/** Red, green, blue and alpha (each from 0 to 1) of any CSS colour. */
export function rgba(cssColour) {
  if (!probe) {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 1;
    probe = canvas.getContext("2d", { willReadFrequently: true });
  }
  probe.clearRect(0, 0, 1, 1);
  probe.fillStyle = cssColour;
  probe.fillRect(0, 0, 1, 1);
  const [r, g, b, a] = probe.getImageData(0, 0, 1, 1).data;
  return [r / 255, g / 255, b / 255, a / 255];
}

/** Seeded generator of uniform random numbers in [0, 1) (mulberry32). */
export function randomSource(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let z = state;
    z = Math.imul(z ^ (z >>> 15), z | 1);
    z ^= z + Math.imul(z ^ (z >>> 7), z | 61);
    return ((z ^ (z >>> 14)) >>> 0) / 4294967296;
  };
}

/** Standard normal random number from a uniform source. */
export function normal(random) {
  return Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
}

/** Short decimal form of a number for labels and tables. */
export function format(value, digits = 3) {
  if (!Number.isFinite(value)) return "∞";
  if (Number.isInteger(value)) return String(value);
  const magnitude = Math.abs(value);
  if (magnitude >= 100) return value.toFixed(0);
  if (magnitude >= 10) return value.toFixed(Math.max(0, digits - 2));
  if (magnitude >= 1) return value.toFixed(Math.max(0, digits - 1));
  return value.toFixed(digits);
}

/** Connect a range input to its <output> and call `onInput` with the number. */
export function bindRange(id, onInput, show = (value) => format(value)) {
  const input = document.getElementById(id);
  const output = document.querySelector(`output[for="${id}"]`);
  const update = () => {
    if (output) output.textContent = show(Number(input.value));
  };
  input.addEventListener("input", () => {
    update();
    onInput(Number(input.value));
  });
  update();
  return {
    get value() {
      return Number(input.value);
    },
    set(value) {
      input.value = String(value);
      update();
    },
    setMax(max, step) {
      input.max = String(max);
      if (step) input.step = String(step);
      update();
    },
    input,
  };
}

/** Run `callback` at most once per animation frame. */
export function oncePerFrame(callback) {
  let pending = false;
  return () => {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => {
      pending = false;
      callback();
    });
  };
}
