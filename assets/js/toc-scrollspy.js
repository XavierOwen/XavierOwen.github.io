(() => {
  "use strict";
  const nav = document.querySelector(".article-toc");
  if (!nav) return;
  const disclosure = nav.querySelector(".article-toc__disclosure");
  const list = nav.querySelector(".toc__left");
  const expand = nav.querySelector(".article-toc__expand");
  if (!disclosure || !list || !expand) return;
  const mobile = window.matchMedia("(max-width: 60rem)");
  const links = Array.from(list.querySelectorAll("a[href^='#']"));
  const targets = links.map(link => {
    try { return document.getElementById(decodeURIComponent(link.hash.slice(1))); }
    catch { return null; }
  });
  if (!targets[0]) return;
  // Art series already have a cover in the body. Reuse it without a second catalogue.
  if (nav.closest(".reading--gallery")) {
    targets.forEach((heading, i) => {
      if (heading?.tagName !== "H2") return;
      let section = heading.nextElementSibling;
      while (section && section.tagName !== "H2") {
        const cover = section.querySelector("img");
        if (cover) {
          const thumb = new Image(42, 34);
          thumb.alt = "";
          thumb.loading = "lazy";
          thumb.src = cover.src;
          links[i].prepend(thumb);
          break;
        }
        section = section.nextElementSibling;
      }
    });
  }
  const groups = [];
  Array.from(list.children).forEach(item => {
    const children = Array.from(item.children).find(child => child.tagName === "UL");
    if (!children) return;
    const button = document.createElement("button");
    button.type = "button";
    button.className = "article-toc__group-toggle";
    const title = item.querySelector("a").textContent.trim();
    item.insertBefore(button, children);
    const group = { item, children, button, title };
    groups.push(group);
    button.addEventListener("click", () => setGroup(group, button.getAttribute("aria-expanded") !== "true"));
  });
  function setGroup(group, open) {
    group.button.setAttribute("aria-expanded", String(open));
    group.children.hidden = !open;
  }
  let allOpen = false;
  let active = -1;
  function updateLabels() {
    const chinese = document.documentElement.dataset.uiLanguage === "zh";
    expand.textContent = allOpen ? (chinese ? "收起其余章节" : "Collapse other chapters") : (chinese ? "展开全部" : "Expand all");
    groups.forEach(({ button, title }) => {
      button.setAttribute("aria-label", (chinese ? "展开或收起 " : "Toggle subsections of ") + title);
    });
  }
  updateLabels();
  document.addEventListener("site-language-change", updateLabels);
  function setActive(index) {
    if (index === active) return;
    active = index;
    links.forEach((link, i) => {
      if (i === index) link.setAttribute("aria-current", "location");
      else link.removeAttribute("aria-current");
    });
    if (!allOpen) groups.forEach(group => setGroup(group, group.item.contains(links[index])));
    if (disclosure.open && links[index]) {
      const box = list.getBoundingClientRect();
      const link = links[index].getBoundingClientRect();
      if (link.top < box.top || link.bottom > box.bottom) list.scrollTop += link.top - box.top;
    }
  }
  function update() {
    const offset = (parseFloat(getComputedStyle(document.documentElement).scrollPaddingTop) || 0)
      + (parseFloat(getComputedStyle(targets[0]).scrollMarginTop) || 0) + 2;
    let index = 0;
    targets.forEach((target, i) => {
      if (target && target.getBoundingClientRect().top <= offset) index = i;
    });
    // A short final section may never reach the masthead. Prefer its fragment
    // at the end of the document without changing the browser's history.
    if (window.scrollY + window.innerHeight >= document.body.scrollHeight - 2) {
      const requested = links.findIndex(link => link.hash === window.location.hash);
      const target = targets[requested];
      const top = target?.getBoundingClientRect().top;
      if (top >= offset - 2 && top < window.innerHeight) index = requested;
    }
    setActive(index);
  }
  expand.hidden = groups.length === 0;
  expand.addEventListener("click", () => {
    allOpen = !allOpen;
    groups.forEach(group => setGroup(group, allOpen || group.item.contains(links[active])));
    updateLabels();
    expand.setAttribute("aria-pressed", String(allOpen));
  });
  function adapt() { disclosure.open = !mobile.matches; }
  adapt();
  mobile.addEventListener("change", adapt);
  nav.addEventListener("keydown", event => {
    if (event.key === "Escape" && mobile.matches && disclosure.open) {
      disclosure.open = false;
      disclosure.querySelector("summary").focus();
    }
  });
  list.addEventListener("click", event => {
    const link = event.target.closest("a[href^='#']");
    if (!link) return;
    // Native anchors create history entries and support modified clicks.
    if (event.button === 0 && !event.ctrlKey && !event.metaKey && !event.shiftKey && !event.altKey && mobile.matches) {
      disclosure.open = false;
    }
  });
  let scheduled = false;
  window.addEventListener("scroll", () => {
    if (scheduled) return;
    scheduled = true;
    window.requestAnimationFrame(() => { update(); scheduled = false; });
  }, { passive: true });
  window.addEventListener("hashchange", update);
  window.addEventListener("load", update);
  window.addEventListener("resize", update);
  update();
})();
