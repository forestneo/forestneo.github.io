// Keep every article link in the static archive. The URL preserves the reader's
// year and page when they follow a link, share the archive, or navigate back.
const archive = document.querySelector(".archive");
const picker = document.querySelector(".year-picker select");
const pagination = document.querySelector(".pagination");
const params = new URLSearchParams(location.search);
const year = params.get("year") || "";
const size = Math.max(1, Number.parseInt(archive.dataset.pageSize, 10) || 12);

function archiveURL(year, page) {
  const url = new URL(location.href);
  url.hash = "";
  if (year) url.searchParams.set("year", year);
  else url.searchParams.delete("year");
  if (page > 1) url.searchParams.set("page", page);
  else url.searchParams.delete("page");
  return url.href;
}

if (picker) {
  picker.value = year;
  if (picker.selectedIndex < 0) picker.value = "";
  picker.parentElement.hidden = false;
  picker.addEventListener("change", () => location.assign(archiveURL(picker.value, 1)));
  // Browsers may restore the changed dropdown instead of the URL on Back.
  window.addEventListener("pageshow", () => { picker.value = selectedYear; });
}

const selectedYear = picker ? picker.value : "";
const groups = archive.querySelectorAll(".year-group");
const entries = [];
for (const group of groups) {
  group.hidden = !!selectedYear && group.dataset.year !== selectedYear;
  if (!group.hidden) entries.push(...group.querySelectorAll("li"));
}
document.querySelector("[data-total]").textContent = entries.length;

const last = Math.ceil(entries.length / size);
if (last > 1) {
  const current = Math.min(last, Math.max(1, Number.parseInt(params.get("page"), 10) || 1));
  const first = (current - 1) * size;
  entries.forEach((entry, i) => { entry.hidden = i < first || i >= first + size; });
  for (const group of groups) {
    if (!group.hidden) group.hidden = !group.querySelector("li:not([hidden])");
  }

  function pageLink(page, text) {
    const active = page === current;
    const enabled = !active && page >= 1 && page <= last;
    const item = document.createElement(enabled ? "a" : "span");
    item.textContent = text;
    if (enabled) item.href = archiveURL(selectedYear, page);
    if (active) item.setAttribute("aria-current", "page");
    return item;
  }

  const pages = document.createElement("span");
  pages.className = "page-numbers";
  for (let i = 1; i <= last; i++) {
    if (i === 1 || i === last || Math.abs(i - current) <= 1) {
      pages.append(pageLink(i, i));
    } else if (i === 2 || i === current + 2) {
      pages.append(pageLink(0, "…"));
    }
  }
  pagination.append(pageLink(current - 1, "← 上页"), pages, pageLink(current + 1, "下页 →"));
  pagination.hidden = false;
}
