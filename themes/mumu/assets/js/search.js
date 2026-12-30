(() => {
  const dialog = document.querySelector("#site-search");
  if (!dialog?.showModal) return;

  const trigger = document.querySelector(".search-trigger");
  const input = dialog.querySelector("input");
  const status = dialog.querySelector(".search-status");
  const results = dialog.querySelector(".search-results");
  let items;
  let loading = false;

  function render() {
    const query = input.value.trim().toLowerCase();
    const words = query.split(/\s+/);
    const hits = query
      ? items.filter(item => words.every(word => item.key.includes(word)))
      : items.slice(0, 10);
    status.textContent = query ? `找到 ${hits.length} 篇` : "最近更新";
    results.replaceChildren();
    for (const item of hits) {
      const link = document.createElement("a");
      link.href = item.url;
      link.textContent = item.title;
      const meta = document.createElement("small");
      meta.textContent = [item.date, item.section, item.tags.slice(0, 2).join(" / ")].filter(Boolean).join("　");
      link.append(meta);
      results.append(link);
    }
    if (!hits.length) results.textContent = "换个标题关键词或标签试试。";
    results.scrollTop = 0;
  }

  async function openSearch() {
    input.value = "";
    dialog.showModal();
    if (loading) return;
    if (!items) {
      loading = true;
      status.textContent = "正在加载文章…";
      try {
        const response = await fetch(dialog.dataset.index);
        if (!response.ok) throw new Error(response.status);
        items = (await response.json()).map(item => ({
          ...item,
          key: [item.title, ...item.tags].join(" ").toLowerCase(),
        }));
        input.addEventListener("input", render);
      } catch {
        status.textContent = "文章加载失败，请稍后重新打开搜索。";
        return;
      } finally {
        loading = false;
      }
    }
    render();
  }

  // Keep result links outside the masthead's navigation styles and landmark.
  document.body.append(dialog);
  dialog.hidden = false;
  trigger.hidden = false;
  trigger.addEventListener("click", openSearch);
  dialog.querySelector("button").addEventListener("click", () => dialog.close());
  dialog.querySelector("form").addEventListener("submit", event => {
    event.preventDefault();
    results.querySelector("a")?.click();
  });
  dialog.addEventListener("click", event => {
    if (event.target !== dialog) return;
    const box = dialog.getBoundingClientRect();
    if (event.clientX < box.left || event.clientX > box.right ||
        event.clientY < box.top || event.clientY > box.bottom) dialog.close();
  });
  document.addEventListener("keydown", event => {
    if (event.key !== "/" || event.defaultPrevented || event.isComposing || event.repeat ||
        event.metaKey || event.ctrlKey || event.altKey || document.querySelector("dialog[open]") ||
        event.target.isContentEditable || event.target.matches("input, textarea, select")) return;
    event.preventDefault();
    openSearch();
  });
})();
