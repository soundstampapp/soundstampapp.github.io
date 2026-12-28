// Ukrainian / English: the visitor's saved choice, else the browser's language (Ukrainian → uk, anything else → en).
{
  const root = document.documentElement;
  const btn = document.getElementById('lang');
  let saved = null;
  try { saved = localStorage.getItem('lang'); } catch (e) {}
  const browser = (navigator.languages || [navigator.language || '']).some(l => /^uk/i.test(l)) ? 'uk' : 'en';
  const set = l => {
    root.lang = l;
    if (btn) btn.textContent = l === 'uk' ? 'EN' : 'UA';
    document.title = document.title.replace(/ — .*$/, '') + (root.dataset[l] ? ' — ' + root.dataset[l] : '');
  };
  set(saved === 'uk' || saved === 'en' ? saved : browser);
  if (btn) btn.addEventListener('click', () => {
    const l = root.lang === 'uk' ? 'en' : 'uk';
    set(l);
    try { localStorage.setItem('lang', l); } catch (e) {}
  });
}
