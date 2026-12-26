(() => {
  "use strict";
  const chinese = () => document.documentElement.dataset.uiLanguage === "zh";
  document.querySelectorAll("details[data-auto-footer]").forEach(details => {
    const footer = document.createElement("div");
    footer.className = "collapse-footer";
    footer.innerHTML = '<button type="button" class="collapse-btn">▲ <span data-language-copy="zh">收起</span><span data-language-copy="en">Collapse</span></button>';
    footer.querySelector("button").addEventListener("click", () => {
      details.open = false;
      details.querySelector("summary")?.focus();
    });
    details.appendChild(footer);
  });

  // Keep table semantics and let only the wide element scroll.
  document.querySelectorAll(".reading .page__content table").forEach(table => {
    if (table.closest(".highlight")) return;
    const wrapper = document.createElement("div");
    wrapper.className = "table-scroll";
    table.before(wrapper);
    wrapper.appendChild(table);
  });

  const copy = document.querySelector("[data-copy-link]");
  if (copy && navigator.clipboard?.writeText) {
    copy.hidden = false;
    copy.addEventListener("click", async () => {
      const status = copy.nextElementSibling;
      try {
        await navigator.clipboard.writeText(location.href);
        status.textContent = chinese() ? "已复制" : "Copied";
      } catch {
        status.textContent = chinese() ? "请复制地址栏中的链接" : "Please copy the address from your browser.";
      }
    });
  }

  const back = document.querySelector("[data-reading-return]");
  if (!back || !document.referrer) return;
  const source = new URL(document.referrer);
  if (source.origin !== location.origin) return;
  const tag = source.pathname.match(/^\/tags\/([^/]+)\/$/);
  const path = source.pathname.match(/^\/(?:en\/)?paths\/([^/]+)\/(archive\/)?$/);
  if (!tag && !path) return;
  const origin = path && Array.from(document.querySelectorAll("#site-nav [data-zh-url]"))
    .find(link => link.dataset.zhUrl === "/paths/" + path[1] + "/");
  if (!origin && !tag) return;
  back.removeAttribute("data-ui-language-link");
  source.hash = "work-" + back.dataset.readingReturn;
  back.href = source.href;
  for (const lang of ["zh", "en"]) {
    const selector = '[data-language-copy="' + lang + '"]';
    const label = tag ? decodeURIComponent(tag[1]) : origin.querySelector(selector).textContent;
    const archive = path && path[2] ? (lang === "zh" ? " · 完整档案" : " · Archive") : "";
    back.querySelector(selector).textContent = (lang === "zh" ? "返回" : "Back to ") + label + archive;
  }
})();
