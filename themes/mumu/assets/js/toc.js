(() => {
  const toc = document.querySelector(".toc");
  const desktop = window.matchMedia("(min-width: 960px)");
  const setLayout = () => { toc.open = desktop.matches; };
  setLayout();
  desktop.addEventListener("change", setLayout);

  document.addEventListener("click", event => {
    if (!desktop.matches && (!toc.contains(event.target) || event.target.closest("a"))) {
      toc.open = false;
    }
  });
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && toc.open && !desktop.matches) {
      toc.open = false;
      toc.querySelector("summary").focus();
    }
  });

  const links = [...toc.querySelectorAll("a[href^='#']")];
  const headings = links.map(link => document.getElementById(decodeURIComponent(link.hash.slice(1))));
  const nav = toc.querySelector("nav");
  let current;
  function revealCurrent() {
    if (!current || !toc.open) return;
    const item = current.getBoundingClientRect();
    const box = nav.getBoundingClientRect();
    if (item.top < box.top) nav.scrollTop += item.top - box.top;
    else if (item.bottom > box.bottom) nav.scrollTop += item.bottom - box.bottom;
  }
  function highlight() {
    // Short final sections cannot always reach the top of the viewport.
    const atEnd = window.scrollY > 0 &&
      window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 1;
    const index = atEnd ? links.length - 1 :
      headings.findLastIndex(heading => heading && heading.getBoundingClientRect().top <= 64);
    const link = links[index];
    if (link === current) return;
    current?.removeAttribute("aria-current");
    current = link;
    current?.setAttribute("aria-current", "location");
    revealCurrent();
  }
  toc.addEventListener("toggle", revealCurrent);
  document.addEventListener("scroll", highlight, { passive: true });
  window.addEventListener("resize", highlight);
  highlight();
})();
