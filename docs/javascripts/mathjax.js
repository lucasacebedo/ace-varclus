window.MathJax = {
  tex: {
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
    processEnvironments: true,
  },
  options: {
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex",
  },
};

document$.subscribe(({ body }) => {
  if (!window.MathJax || !MathJax.typesetPromise) {
    return;
  }

  MathJax.startup.output.clearCache();
  MathJax.typesetClear([body]);
  MathJax.texReset();
  MathJax.typesetPromise([body]).catch((error) => {
    console.error("MathJax rendering failed", error);
  });
});
