"use strict";
// Light/dark theme. Follows the system setting until someone uses the switch;
// that choice is then remembered on this computer. Loaded in <head> so the
// saved theme applies before the first paint.
(function () {
  const root = document.documentElement, KEY = "bcrs-theme";
  const media = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;
  try {
    const saved = localStorage.getItem(KEY);
    if (saved === "dark" || saved === "light") root.dataset.theme = saved;
  } catch (error) { /* Storage blocked: follow the system setting. */ }

  const isDark = () => root.dataset.theme ? root.dataset.theme === "dark" : Boolean(media && media.matches);
  function sync() {
    const toggle = document.getElementById("theme-toggle");
    if (!toggle) return;
    const dark = isDark();
    toggle.setAttribute("aria-checked", String(dark));
    toggle.title = dark ? "Switch to light mode" : "Switch to dark mode";
  }
  document.addEventListener("DOMContentLoaded", () => {
    const toggle = document.getElementById("theme-toggle");
    if (!toggle) return;
    sync();
    toggle.addEventListener("click", () => {
      const next = isDark() ? "light" : "dark";
      root.classList.add("theme-changing");
      root.dataset.theme = next;
      try { localStorage.setItem(KEY, next); } catch (error) { /* Not remembered. */ }
      sync();
      setTimeout(() => root.classList.remove("theme-changing"), 450);
    });
    if (media && media.addEventListener) media.addEventListener("change", sync);
  });
})();
