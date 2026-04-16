function initGraphWidget() {
  if (typeof initUniDomainGraph !== "function") {
    return;
  }

  window.uniDomainGraphWidget = initUniDomainGraph({
    mountId: "unidomain-graph-widget",
    height: "clamp(620px, 68vh, 1080px)",
    runLayoutOnLoad: false,
    nodeSize: 30,
    edgeWidth: 2.0,
    views: [
      {
        id: "domain-a",
        title: "Unified Domain (10% Sample)",
        data: window.UNIFIED_GRAPH_DATA,
        initialZoom: 0.55,
        initialPanX: 0,
        initialPanY: 0
      },
      {
        id: "domain-b",
        title: "Meta Domain (Planning Domain)",
        data: window.META_GRAPH_DATA,
        initialZoom: 0.8,
        initialPanX: 0,
        initialPanY: 0
      }
    ]
  });
}

function buildTabs(containerId, items, onSelect) {
      const root = document.getElementById(containerId);
      if (!root) return;
      root.innerHTML = "";
      items.forEach((item, index) => {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "tab-button" + (index === 0 ? " active" : "");
        button.innerHTML = item.buttonHtml || item.label;
        button.addEventListener("click", function () {
          root.querySelectorAll(".tab-button").forEach(btn => btn.classList.remove("active"));
          button.classList.add("active");
          onSelect(item, index);
        });
        root.appendChild(button);
      });
    }



        function setGraphViewDescription(key) {
      const primary = document.getElementById("graph-view-note-primary");
      const secondary = document.getElementById("graph-view-note-secondary");
      const copy = GRAPH_VIEW_DESCRIPTIONS[key] || GRAPH_VIEW_DESCRIPTIONS.unified;
      if (primary) primary.innerHTML = copy.primary;
      if (secondary) secondary.textContent = copy.secondary;
    }

    function inferGraphViewKey() {
      const widget = document.getElementById("unidomain-graph-widget");
      if (!widget) return "unified";
      const active = widget.querySelector("button.active, button.is-active, [role='button'].active, [aria-pressed='true']");
      const text = (active ? active.textContent : widget.textContent || "").toLowerCase();
      if (text.includes("meta")) return "meta";
      return "unified";
    }

    function attachGraphAuxUI() {
      const widget = document.getElementById("unidomain-graph-widget");
      const tips = document.getElementById("graph-tip-anchor");
      if (!widget || !tips) return;

      const tryAttach = function () {
        const allDivs = Array.from(widget.querySelectorAll("div"));
        const toolbar = allDivs.find(function (el) {
          const buttons = el.querySelectorAll("button, [role='button']");
          return buttons.length >= 2 && el.textContent && el.textContent.trim().length > 0;
        });

        if (!toolbar) {
          return false;
        }

        toolbar.classList.add("graph-controls-row");
        if (tips.parentElement !== toolbar) {
          toolbar.appendChild(tips);
        }
        return true;
      };

      if (tryAttach()) return;

      let attempts = 0;
      const timer = window.setInterval(function () {
        attempts += 1;
        if (tryAttach() || attempts > 40) {
          window.clearInterval(timer);
        }
      }, 200);
    }

    function setupGraphViewNote() {
      const widget = document.getElementById("unidomain-graph-widget");
      if (!widget) return;

      const updateNote = function () {
        window.requestAnimationFrame(function () {
          setGraphViewDescription(inferGraphViewKey());
        });
      };

      setGraphViewDescription("unified");

      widget.addEventListener("click", function (event) {
        if (!event.target.closest("button, [role='button']")) return;
        updateNote();
      }, { passive: true });

      widget.addEventListener("keyup", function (event) {
        if (!event.target.closest("button, [role='button']")) return;
        updateNote();
      });

      const observer = new MutationObserver(function () {
        updateNote();
      });

      observer.observe(widget, {
        childList: true,
        subtree: true,
        attributes: true,
        attributeFilter: ["class", "aria-pressed"]
      });

      window.setTimeout(updateNote, 250);
      window.setTimeout(updateNote, 800);
    }

    function mountGraphTipsBesideControls() {
      const widget = document.getElementById("unidomain-graph-widget");
      const tip = document.getElementById("graph-tip-anchor");
      if (!widget || !tip) return;

      const tryMount = function () {
        const buttons = Array.from(widget.querySelectorAll("button, [role='button']"));
        if (!buttons.length) return false;

        let controlRow = null;
        for (const button of buttons) {
          const parent = button.parentElement;
          if (!parent) continue;
          const siblings = parent.querySelectorAll("button, [role='button']");
          if (siblings.length >= 2) {
            controlRow = parent;
            break;
          }
        }

        if (!controlRow) {
          controlRow = buttons[0].parentElement;
        }
        if (!controlRow) return false;

        const mountedAlready = tip.parentElement === controlRow;
        if (!mountedAlready) {
          controlRow.appendChild(tip);
        }
        tip.classList.add("graph-tip-mounted");
        return true;
      };

      if (tryMount()) return;

      const observer = new MutationObserver(function () {
        if (tryMount()) {
          observer.disconnect();
        }
      });

      observer.observe(widget, { childList: true, subtree: true });

      window.setTimeout(function () {
        tryMount();
      }, 250);

      window.setTimeout(function () {
        tryMount();
      }, 800);
    }

    function initActionCarousel() {
      const track = document.getElementById("action-carousel-track");
      const dotsWrap = document.getElementById("action-dots");
      const captionEl = document.getElementById("action-caption");
      const prevBtn = document.getElementById("action-prev");
      const nextBtn = document.getElementById("action-next");
      if (!track || !dotsWrap || !captionEl) return;

      track.innerHTML = "";
      dotsWrap.innerHTML = "";

      ACTION_DATA.forEach((item, index) => {
        const slide = document.createElement("div");
        slide.className = "carousel-slide";
        const img = document.createElement("img");
        img.src = item.image;
        img.alt = item.caption;
        slide.appendChild(img);
        track.appendChild(slide);

        const dot = document.createElement("span");
        dot.className = "carousel-dot" + (index === 0 ? " active" : "");
        dot.addEventListener("click", function () {
          state.index = index;
          update();
        });
        dotsWrap.appendChild(dot);
      });

      const state = { index: 0 };

      function update() {
        track.style.transform = "translateX(" + (-100 * state.index) + "%)";
        captionEl.textContent = ACTION_DATA[state.index].caption;
        dotsWrap.querySelectorAll(".carousel-dot").forEach((dot, i) => {
          dot.classList.toggle("active", i === state.index);
        });
      }

      if (prevBtn) {
        prevBtn.addEventListener("click", function () {
          state.index = (state.index - 1 + ACTION_DATA.length) % ACTION_DATA.length;
          update();
        });
      }

      if (nextBtn) {
        nextBtn.addEventListener("click", function () {
          state.index = (state.index + 1) % ACTION_DATA.length;
          update();
        });
      }

      update();
    }


    function escapeHtml(text) {
      return text
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;");
    }

    function formatPDDLProblem(text) {
      let html = escapeHtml(text);

      html = html.replace(/\(:(domain|objects|init|goal)\b/g, function (match, section) {
        return '(<span class="pddl-section">:' + section + '</span>';
      });

      html = html.replace(/\((define|problem)\b/g, function (match, keyword) {
        return '(<span class="pddl-keyword">' + keyword + '</span>';
      });

      html = html.replace(/\((and|not)\b/g, function (match, keyword) {
        return '(<span class="pddl-logic">' + keyword + '</span>';
      });

      html = html.replace(/<span class="pddl-keyword">problem<\/span>\s+([^\s()]+)/g, function (match, name) {
        return '<span class="pddl-keyword">problem</span> <span class="pddl-name">' + name + '</span>';
      });

      html = html.replace(/<span class="pddl-section">:domain<\/span>\s+([^\s()]+)/g, function (match, name) {
        return '<span class="pddl-section">:domain</span> <span class="pddl-domain">' + name + '</span>';
      });

      html = html.replace(/\((?!<span class="pddl-(?:keyword|section|logic))/g, '<span class="dim-paren">(</span>');
      html = html.replace(/\)/g, '<span class="dim-paren">)</span>');

      html = html.replace(
        /<span class="dim-paren">\(<\/span>(?!<span class="pddl-(?:keyword|section|logic))([A-Za-z_][A-Za-z0-9_-]*)/g,
        function (match, name) {
          return '<span class="dim-paren">(</span><span class="pddl-predicate">' + name + '</span>';
        }
      );

      return html;
    }

    function formatPlan(text) {
      return escapeHtml(text)
        .replace(/\(([\w-]+)/g, function (match, op) {
          return '(<span class="plan-operator">' + op + '</span>';
        });
    }


    function initTaskDemos() {
      const imageEl = document.getElementById("task-demo-image");
      const instructionEl = document.getElementById("task-demo-instruction");
      const problemEl = document.getElementById("task-problem-pane");
      const planEl = document.getElementById("task-plan-pane");

      function select(item) {
        imageEl.src = item.image;
        imageEl.alt = item.label;
        instructionEl.textContent = item.instruction;
        problemEl.innerHTML = formatPDDLProblem(item.problem);
        planEl.innerHTML = formatPlan(item.plan);
        problemEl.scrollTop = 0;
        planEl.scrollTop = 0;
        requestAnimationFrame(function () {
          problemEl.scrollTop = 0;
          planEl.scrollTop = 0;
        });
      }

      buildTabs("task-demo-tabs", TASK_DEMOS, select);
      select(TASK_DEMOS[0]);
    }

    function initSupplementTabs() {
      const imageEl = document.getElementById("supplement-image");
      const captionEl = document.getElementById("supplement-caption");
      function select(item) {
        imageEl.src = item.image;
        imageEl.alt = item.caption;
        captionEl.textContent = item.caption;
      }
      buildTabs("supplement-tabs", SUPPLEMENT_DATA, select);
      select(SUPPLEMENT_DATA[0]);
    }

    function initBibtexCopy() {
      const button = document.getElementById("copy-bibtex");
      const textEl = document.getElementById("bibtex-content");
      if (!button || !textEl) return;

      button.addEventListener("click", async function () {
        const text = textEl.textContent;
        const originalLabel = button.textContent;
        try {
          await navigator.clipboard.writeText(text);
          button.textContent = "Copied";
        } catch (err) {
          const range = document.createRange();
          range.selectNodeContents(textEl);
          const selection = window.getSelection();
          selection.removeAllRanges();
          selection.addRange(range);
          try {
            document.execCommand("copy");
            button.textContent = "Copied";
          } catch (copyErr) {
            button.textContent = "Copy failed";
          }
          selection.removeAllRanges();
        }

        window.setTimeout(function () {
          button.textContent = originalLabel;
        }, 1400);
      });
    }

document.addEventListener("DOMContentLoaded", function () {
  initGraphWidget();
  attachGraphAuxUI();
  setupGraphViewNote();
  mountGraphTipsBesideControls();
  initActionCarousel();
  initTaskDemos();
  initSupplementTabs();
  initBibtexCopy();
});
