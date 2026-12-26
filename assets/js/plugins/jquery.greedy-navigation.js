/* Move the original navigation nodes between two lists without cloning them. */
$(function () {
  var nav = document.getElementById("site-nav");
  if (!nav) return;
  var button = nav.querySelector(":scope > button");
  var visible = nav.querySelector(".visible-links");
  var overflow = nav.querySelector(".hidden-links");
  if (!button || !visible || !overflow) return;

  var items = Array.from(visible.children);
  var movable = items.filter(function (item) { return !item.classList.contains("persist"); });
  var frame = 0;
  button.setAttribute("aria-expanded", "false");
  overflow.id = overflow.id || "site-nav-overflow";
  button.setAttribute("aria-controls", overflow.id);

  function closeMenu() {
    overflow.classList.add("hidden");
    button.classList.remove("close");
    button.setAttribute("aria-expanded", "false");
  }

  function updateNav() {
    // Restore in original order using appendChild, which moves each node once.
    var focused = document.activeElement;
    items.forEach(function (item) { visible.appendChild(item); });
    button.classList.remove("hidden");
    var available = nav.clientWidth;
    var buttonWidth = button.getBoundingClientRect().width + 12;
    button.classList.add("hidden");
    var remaining = movable.slice();
    function width() { return visible.getBoundingClientRect().width; }
    if (width() > available) {
      button.classList.remove("hidden");
      while (remaining.length && width() > available - buttonWidth) {
        overflow.insertBefore(remaining.pop(), overflow.firstChild);
      }
    }
    if (!overflow.children.length) {
      button.classList.add("hidden");
      closeMenu();
    }
    button.setAttribute("count", overflow.children.length);
    if (focused && nav.contains(focused) && document.activeElement !== focused) {
      if (overflow.contains(focused) && overflow.classList.contains("hidden")) button.focus();
      else focused.focus();
    }
    var height = $(".masthead").height();
    $("body").css("padding-top", height + "px");
    $(".sidebar").css("padding-top", $(".author__urls-wrapper button").is(":visible") ? "" : height + "px");
  }

  function scheduleUpdate() {
    if (frame) return;
    frame = window.requestAnimationFrame(function () { frame = 0; updateNav(); });
  }
  button.addEventListener("click", function () {
    var open = overflow.classList.contains("hidden");
    overflow.classList.toggle("hidden", !open);
    button.classList.toggle("close", open);
    button.setAttribute("aria-expanded", String(open));
  });
  nav.addEventListener("keydown", function (event) {
    if (event.key === "Escape" && !overflow.classList.contains("hidden")) {
      closeMenu();
      button.focus();
    }
  });
  document.addEventListener("click", function (event) {
    if (!nav.contains(event.target)) closeMenu();
  });
  $(window).on("resize", scheduleUpdate);
  if (window.screen.orientation && window.screen.orientation.addEventListener) {
    window.screen.orientation.addEventListener("change", scheduleUpdate);
  }
  document.addEventListener("site-language-change", scheduleUpdate);
  if (typeof ResizeObserver !== "undefined") new ResizeObserver(scheduleUpdate).observe(nav);
  if (document.fonts) document.fonts.ready.then(scheduleUpdate);
  updateNav();
});
