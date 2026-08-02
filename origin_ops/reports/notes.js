// notes.js — shared MathJax 3 + Mermaid configuration for a folder of HTML notes.
// Every page loads this BEFORE the MathJax CDN script. One edit here propagates
// to every page on the next (hard-)refresh. No build step.

window.MathJax = {
  tex: {
    inlineMath: [['$', '$'], ['\\(', '\\)']],
    displayMath: [['$$', '$$'], ['\\[', '\\]']],
    processEscapes: true,
    // ── Custom macros ────────────────────────────────────────────────
    // Add one entry per shorthand. Double every backslash (JS string).
    //   parameterless:  name: '\\replacement'
    //   with N args:     name: ['\\replacement using #1 .. #N', N]
    // Port a paper's \newcommand preamble here BEFORE using the macros,
    // then run scripts/audit_macros.py to confirm none are undefined.
    macros: {
      // blackboard named sets
      RR: '\\mathbb{R}',
      NN: '\\mathbb{N}',
      ZZ: '\\mathbb{Z}',
      QQ: '\\mathbb{Q}',
      CC: '\\mathbb{C}',
      EE: '\\mathbb{E}',
      PP: '\\mathbb{P}',
      // common operators (multi-letter -> \mathrm so they don't render italic)
      sgn: '\\mathrm{sgn}',
      tr: '\\mathrm{tr}',
      diag: '\\mathrm{diag}',
      argmin: '\\mathop{\\mathrm{arg\\,min}}',
      argmax: '\\mathop{\\mathrm{arg\\,max}}',
      Var: '\\mathrm{Var}',
      Cov: '\\mathrm{Cov}',
      Unif: '\\mathrm{Unif}',
      // indicator
      ind: '\\mathbf{1}',
      // example shorthands (delete/replace with your source's preamble)
      eps: '\\varepsilon',
      hf: '\\hat{f}'
    }
  },
  options: {
    // Never typeset math that appears inside these tags (so $x$ in <code> is literal).
    skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code']
  },
  startup: {
    typeset: true,
    // After typesetting, stamp each rendered container with its original TeX
    // source so copy events can recover LaTeX instead of rendered glyphs.
    pageReady: function () {
      return MathJax.startup.defaultPageReady().then(function () {
        try {
          var math = MathJax.startup.document.math;
          for (var item of math) {
            if (item && item.typesetRoot && typeof item.math === 'string') {
              item.typesetRoot.setAttribute('data-latex', item.math);
            }
          }
        } catch (e) { /* no-op — copy falls back to default */ }
      });
    }
  }
};

// Copy-as-LaTeX: when a selection containing rendered MathJax is copied,
// replace each <mjx-container> with its original TeX source
// ($...$ inline, $$...$$ display) so pastes are lossless.
document.addEventListener('copy', function (e) {
  var sel = window.getSelection();
  if (!sel || sel.isCollapsed) return;
  var fragment = sel.getRangeAt(0).cloneContents();
  var containers = fragment.querySelectorAll('mjx-container[data-latex]');
  if (containers.length === 0) return; // no math in selection — default copy
  containers.forEach(function (c) {
    var latex = c.getAttribute('data-latex') || '';
    var isDisplay = c.getAttribute('display') === 'true';
    var wrapped = isDisplay ? '$$' + latex + '$$' : '$' + latex + '$';
    c.replaceWith(document.createTextNode(wrapped));
  });
  var div = document.createElement('div');
  div.appendChild(fragment);
  e.clipboardData.setData('text/plain', div.textContent);
  e.preventDefault();
});

// Mermaid theme (optional). On a page that draws a diagram, load the Mermaid
// script and call mermaid.initialize(window.__mermaidConfig).
window.__mermaidConfig = {
  startOnLoad: true,
  theme: 'neutral',
  themeVariables: {
    fontFamily: '-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
    fontSize: '14px',
    primaryColor: '#fdfcf6',
    primaryBorderColor: '#8a6c1c',
    primaryTextColor: '#1f1f1f',
    lineColor: '#7a7060',
    edgeLabelBackground: '#fbfaf6'
  },
  flowchart: { curve: 'basis', useMaxWidth: true, htmlLabels: true, padding: 12 },
  securityLevel: 'loose'
};
