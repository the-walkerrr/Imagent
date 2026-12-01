(function () {
  'use strict';
  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };
  var root = document.documentElement;

  /* ---- theme ---- */
  var themeBtn = $('#theme');
  function currentTheme() {
    return root.dataset.theme || (matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark');
  }
  function paintThemeIcon() {
    var use = $('use', themeBtn);
    if (use) use.setAttribute('href', currentTheme() === 'dark' ? '#i-sun' : '#i-moon');
  }
  themeBtn.addEventListener('click', function () {
    var next = currentTheme() === 'dark' ? 'light' : 'dark';
    root.dataset.theme = next;
    try { localStorage.setItem('imagent-theme', next); } catch (e) {}
    paintThemeIcon();
  });
  paintThemeIcon();

  /* ---- mobile drawer ---- */
  function setNav(open) { document.body.classList.toggle('nav-open', open); }
  $('#menu').addEventListener('click', function () { setNav(!document.body.classList.contains('nav-open')); });
  $('#scrim').addEventListener('click', function () { setNav(false); });
  $$('#side a').forEach(function (a) { a.addEventListener('click', function () { setNav(false); }); });

  /* ---- sidebar filter and "/" shortcut ---- */
  var filter = $('#filter');
  filter.addEventListener('input', function () {
    var q = filter.value.trim().toLowerCase();
    $$('#side a').forEach(function (a) { a.hidden = !!q && a.textContent.toLowerCase().indexOf(q) < 0; });
    $$('#side h6').forEach(function (h) {
      var n = h.nextElementSibling, any = false;
      while (n && n.tagName === 'A') { if (!n.hidden) any = true; n = n.nextElementSibling; }
      h.hidden = !any;
    });
  });
  filter.addEventListener('keydown', function (e) {
    if (e.key === 'Enter') {
      var first = $$('#side a').filter(function (a) { return !a.hidden; })[0];
      if (first) { first.click(); filter.blur(); }
    }
    if (e.key === 'Escape') { filter.value = ''; filter.dispatchEvent(new Event('input')); filter.blur(); }
  });
  document.addEventListener('keydown', function (e) {
    var t = e.target.tagName;
    if (e.key === '/' && t !== 'INPUT' && t !== 'TEXTAREA') { e.preventDefault(); setNav(true); filter.focus(); }
  });

  /* ---- headings: anchors ---- */
  $$('main h3').forEach(function (h) {
    if (!h.id) return;
    var a = document.createElement('a');
    a.className = 'anchor'; a.href = '#' + h.id; a.textContent = '#';
    a.setAttribute('aria-label', 'Link to this section');
    h.appendChild(a);
  });

  /* ---- copy buttons ---- */
  var copyIcon = '<svg class="ico" aria-hidden="true"><use href="#i-copy"/></svg>';
  var okIcon = '<svg class="ico" aria-hidden="true"><use href="#i-check"/></svg>';
  function copy(text, btn) {
    var done = function () {
      btn.innerHTML = okIcon + 'copied';
      setTimeout(function () { btn.innerHTML = copyIcon + 'copy'; }, 1400);
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(done, function () {});
    } else {
      var ta = document.createElement('textarea');
      ta.value = text; document.body.appendChild(ta); ta.select();
      try { document.execCommand('copy'); done(); } catch (e) {}
      ta.remove();
    }
  }
  $$('pre').forEach(function (pre) {
    if (pre.classList.contains('logo') || pre.closest('.term')) return;
    var b = document.createElement('button');
    b.className = 'copy'; b.type = 'button'; b.innerHTML = copyIcon + 'copy';
    b.addEventListener('click', function () { copy(pre.querySelector('code').innerText.replace(/\n$/, ''), b); });
    pre.appendChild(b);
  });
  $$('.install .copy').forEach(function (b) { b.addEventListener('click', function () { copy(b.dataset.copy, b); }); });

  /* ---- tabs ---- */
  $$('[data-tabs]').forEach(function (box) {
    var tabs = $$('[role=tab]', box), panels = $$('[role=tabpanel]', box);
    var guess = /Mac/i.test(navigator.platform) ? 0 : /Win/i.test(navigator.platform) ? 2 : 1;
    function show(i) {
      tabs.forEach(function (t, j) { t.setAttribute('aria-selected', String(j === i)); });
      panels.forEach(function (p, j) { p.hidden = j !== i; });
    }
    tabs.forEach(function (t, i) { t.addEventListener('click', function () { show(i); }); });
    show(guess);
  });

  /* ---- scroll spy ---- */
  var links = {};
  $$('#side a').forEach(function (a) { links[a.getAttribute('href').slice(1)] = a; });
  var sections = $$('main section[id]').filter(function (s) { return links[s.id]; });
  function spy() {
    var y = window.scrollY + 120, cur = sections[0];
    sections.forEach(function (s) { if (s.offsetTop <= y) cur = s; });
    if (window.innerHeight + window.scrollY >= document.body.scrollHeight - 4) cur = sections[sections.length - 1];
    Object.keys(links).forEach(function (k) { links[k].classList.toggle('on', !!cur && k === cur.id); });
    $('#toplink').classList.toggle('show', window.scrollY > 900);
  }
  var ticking = false;
  window.addEventListener('scroll', function () {
    if (!ticking) { ticking = true; requestAnimationFrame(function () { spy(); ticking = false; }); }
  }, { passive: true });
  window.addEventListener('resize', spy);
  spy();
})();
