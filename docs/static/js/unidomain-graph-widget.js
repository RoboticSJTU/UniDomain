(function () {
    const STYLE_ID = "unidomain-graph-widget-style";

    function injectStyles() {
        if (document.getElementById(STYLE_ID)) return;

        const style = document.createElement("style");
        style.id = STYLE_ID;
        style.textContent = `
      .udg-shell {
        position: relative;
        width: 100%;
        height: 100%;
        display: flex;
        flex-direction: column;
        gap: 12px;
      }

        .udg-toolbar-host {
        position: relative;
        z-index: 20;
        flex: 0 0 auto;

        display: flex;
        justify-content: center;
        align-items: center;
        }

      .udg-root {
        position: relative;
        flex: 1 1 auto;
        min-height: 0;
        width: 100%;
        overflow: hidden;
        border-radius: 14px;
        background:
          radial-gradient(circle at 20% 20%, rgba(68, 120, 255, 0.16), transparent 28%),
          radial-gradient(circle at 80% 18%, rgba(0, 214, 201, 0.12), transparent 26%),
          radial-gradient(circle at 50% 78%, rgba(97, 84, 255, 0.12), transparent 30%),
          linear-gradient(180deg, #07111d 0%, #091726 48%, #07111b 100%);
      }

      .udg-root::before {
        content: "";
        position: absolute;
        inset: 0;
        pointer-events: none;
        background-image:
          linear-gradient(rgba(130, 168, 255, 0.06) 1px, transparent 1px),
          linear-gradient(90deg, rgba(130, 168, 255, 0.06) 1px, transparent 1px);
        background-size: 28px 28px;
        mask-image: radial-gradient(circle at center, black 35%, transparent 88%);
        opacity: 0.28;
      }

      .udg-panel {
        position: absolute;
        inset: 0;
        width: 100%;
        height: 100%;
      }

      .udg-empty {
        position: absolute;
        inset: 0;
        display: none;
        align-items: center;
        justify-content: center;
        text-align: center;
        padding: 24px;
        color: rgba(236, 244, 255, 0.82);
        font-family: "Castoro", "Times New Roman", serif;
        font-size: 1.05rem;
        line-height: 1.7;
        z-index: 5;
        pointer-events: none;
      }

        .udg-switcher {
        display: inline-flex;
        align-items: center;
        gap: 12px;
        padding: 10px 14px;
        border-radius: 14px;
        backdrop-filter: blur(14px);
        background: rgba(8, 18, 32, 0.72);
        border: 1px solid rgba(120, 163, 255, 0.20);
        box-shadow:
            0 10px 40px rgba(0, 0, 0, 0.28),
            inset 0 1px 0 rgba(255, 255, 255, 0.05);
        }

      .udg-switcher.hidden {
        display: none;
      }

        .udg-switcher-title {
        min-width: 160px;
        max-width: 320px;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
        text-align: center;

        color: #f5f9ff;
        font-size: 15px;
        font-weight: 700;
        line-height: 1.1;
        user-select: none;
        }

        .udg-switcher-btn {
        width: 38px;
        height: 38px;
        border: 1px solid rgba(110, 155, 255, 0.26);
        background: linear-gradient(180deg, rgba(33, 70, 132, 0.98), rgba(23, 48, 98, 0.98));
        color: #f3f8ff;
        border-radius: 10px;
        cursor: pointer;
        font-size: 20px;
        font-weight: 700;
        line-height: 1;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        transition: transform 120ms ease, border-color 120ms ease, opacity 120ms ease;
        }

      .udg-switcher-btn:hover {
        transform: translateY(-1px);
        border-color: rgba(150, 187, 255, 0.45);
      }

        .udg-switcher-index {
        color: rgba(220, 232, 255, 0.84);
        font-size: 13px;
        font-weight: 600;
        line-height: 1;
        user-select: none;
        }
    `;
        document.head.appendChild(style);
    }

    function toFiniteNumber(v) {
        const n = Number(v);
        return Number.isFinite(n) ? n : null;
    }

    function nowMs() {
        return (window.performance && typeof performance.now === "function")
            ? performance.now()
            : Date.now();
    }

    function normalizeId(v) {
        if (v == null) return null;
        if (typeof v === "object" && v.id != null) return String(v.id);
        return String(v);
    }

    function isNodeObject(obj) {
        return !!obj && obj.id != null && obj.source == null && obj.target == null;
    }

    function safeCall(fnName, obj) {
        if (obj && typeof obj[fnName] === "function") {
            try {
                return obj[fnName]();
            } catch (_) { }
        }
        return undefined;
    }

    function makeEdgeBaseKey(source, target, label, type) {
        return [normalizeId(source), normalizeId(target), label || "", type || ""].join("__");
    }

    function hasPresetPositions(data) {
        if (!data || !Array.isArray(data.nodes) || data.nodes.length === 0) return false;
        return data.nodes.every(function (n) {
            return toFiniteNumber(n.x) !== null && toFiniteNumber(n.y) !== null;
        });
    }

    function normalizeGraphData(newData) {
        const nodes = (newData.nodes || []).map(function (n) {
            const node = {
                group: "predicate",
                ...n,
                id: normalizeId(n.id)
            };

            const x = toFiniteNumber(n.x);
            const y = toFiniteNumber(n.y);
            if (x !== null) node.x = x;
            if (y !== null) node.y = y;

            return node;
        });

        const seen = new Map();
        const links = (newData.links || []).map(function (e, i) {
            const source = normalizeId(e.source);
            const target = normalizeId(e.target);
            const label = e.label || "";
            const type = e.type || "";
            const baseKey = makeEdgeBaseKey(source, target, label, type);
            const occ = seen.get(baseKey) || 0;
            seen.set(baseKey, occ + 1);

            return {
                ...e,
                id: e.id || ("e_" + (i + 1)),
                source: source,
                target: target,
                label: label,
                type: type,
                _edgeKey: baseKey + "__" + occ
            };
        });

        return { nodes: nodes, links: links };
    }

    function initUniDomainGraph(options) {
        injectStyles();

        const config = {
            mountId: options && options.mountId ? options.mountId : null,
            mount: options && options.mount ? options.mount : null,

            controlsMountId: options && options.controlsMountId ? options.controlsMountId : null,
            controlsMount: options && options.controlsMount ? options.controlsMount : null,

            data: options && options.data ? options.data : null,
            views: Array.isArray(options && options.views) ? options.views : null,

            height: options && options.height != null ? options.height : 760,
            wheelZoom: options && options.wheelZoom != null ? options.wheelZoom : 1.18,
            nodeSize: options && options.nodeSize != null ? options.nodeSize : 30,
            edgeWidth: options && options.edgeWidth != null ? options.edgeWidth : 2.0,
            runLayoutOnLoad: !!(options && options.runLayoutOnLoad),

            initialZoom: options && options.initialZoom != null ? options.initialZoom : 0.72,
            initialPanX: options && options.initialPanX != null ? options.initialPanX : 0,
            initialPanY: options && options.initialPanY != null ? options.initialPanY : 0,

            layout: {
                neighberForce: options && options.layout && options.layout.neighberForce != null ? options.layout.neighberForce : 5.0,
                attraction: options && options.layout && options.layout.attraction != null ? options.layout.attraction : 0.05,
                forceScale: options && options.layout && options.layout.forceScale != null ? options.layout.forceScale : 5.0
            }
        };

        const mount = config.mount ? config.mount : document.getElementById(config.mountId);
        if (!mount) {
            console.error("[UniDomainGraph] mount element not found.");
            return null;
        }

        const heightValue = typeof config.height === "number"
            ? config.height + "px"
            : String(config.height);

        mount.style.position = "relative";
        mount.style.width = "100%";
        mount.style.height = heightValue;

        mount.innerHTML = `
      <div class="udg-shell">
        <div class="udg-toolbar-host"></div>
        <div class="udg-root">
          <div class="udg-panel"></div>
          <div class="udg-empty"></div>
        </div>
      </div>
    `;

        const shell = mount.querySelector(".udg-shell");
        const toolbarHost = mount.querySelector(".udg-toolbar-host");
        const root = mount.querySelector(".udg-root");
        const panel = mount.querySelector(".udg-panel");
        const emptyEl = mount.querySelector(".udg-empty");

        const switcherEl = document.createElement("div");
        switcherEl.className = "udg-switcher hidden";
        switcherEl.innerHTML = `
      <button class="udg-switcher-btn udg-prev-btn" type="button" aria-label="Previous graph">‹</button>
      <div class="udg-switcher-title"></div>
      <div class="udg-switcher-index"></div>
      <button class="udg-switcher-btn udg-next-btn" type="button" aria-label="Next graph">›</button>
    `;

        const externalControlsHost = config.controlsMount
            ? config.controlsMount
            : (config.controlsMountId ? document.getElementById(config.controlsMountId) : null);

        (externalControlsHost || toolbarHost).appendChild(switcherEl);

        const prevBtn = switcherEl.querySelector(".udg-prev-btn");
        const nextBtn = switcherEl.querySelector(".udg-next-btn");
        const titleEl = switcherEl.querySelector(".udg-switcher-title");
        const indexEl = switcherEl.querySelector(".udg-switcher-index");

        const palette = {
            predicate: "154,124,255",
            operator: "0,213,201",

            edge: "120,150,210",
            edgeDim: "28,34,44",
            dimNode: "52,60,76",

            hoverNode: "48,255,140",
            hoverEdge: "48,255,140",

            focusNode: "48,255,140",
            focusEdge: "48,255,140",

            label: "242,247,255"
        };

        const normalizedViews = (config.views && config.views.length > 0)
            ? config.views.map(function (view, i) {
                return {
                    id: view && view.id ? String(view.id) : ("view_" + i),
                    title: view && view.title ? String(view.title) : ("Graph " + (i + 1)),
                    data: view ? view.data : null,
                    initialZoom: view && view.initialZoom != null ? view.initialZoom : config.initialZoom,
                    initialPanX: view && view.initialPanX != null ? view.initialPanX : config.initialPanX,
                    initialPanY: view && view.initialPanY != null ? view.initialPanY : config.initialPanY
                };
            })
            : [{
                id: "default",
                title: "Graph",
                data: config.data,
                initialZoom: config.initialZoom,
                initialPanX: config.initialPanX,
                initialPanY: config.initialPanY
            }];

        const state = {
            shell: shell,
            root: root,
            container: panel,
            emptyEl: emptyEl,

            graph: null,
            rawData: null,

            hoveredNodeId: null,
            focusedNodeId: null,

            layoutRunner: null,
            layoutRaf: 0,
            layoutReady: false,

            pointerDown: false,
            pointerDragged: false,
            downPos: null,
            lastPointerClient: null,

            hoverCandidateId: null,
            hoverCandidateSince: 0,
            hoverFreezeUntil: 0,

            eventsBound: false,
            boundTarget: null,

            views: normalizedViews,
            currentViewIndex: 0,
            viewStates: new Map()
        };

        function getCurrentView() {
            return state.views[state.currentViewIndex] || null;
        }

        function showMessage(text) {
            state.emptyEl.textContent = text || "";
            state.emptyEl.style.display = "flex";
        }

        function hideMessage() {
            state.emptyEl.style.display = "none";
            state.emptyEl.textContent = "";
        }

        function getNodeColor(group) {
            if (group === "predicate") return palette.predicate;
            if (group === "operator") return palette.operator;
            return "110,168,255";
        }

        function resetHoverCandidate() {
            state.hoverCandidateId = null;
            state.hoverCandidateSince = 0;
        }

        function commitHoveredNode(nextHovered) {
            const normalized = nextHovered == null ? null : String(nextHovered);
            if (String(normalized) === String(state.hoveredNodeId)) {
                resetHoverCandidate();
                return;
            }
            state.hoveredNodeId = normalized;
            resetHoverCandidate();
            updateStylesOnly();
        }

        function getFocusSets() {
            if (!state.focusedNodeId || !state.rawData) return null;

            const center = String(state.focusedNodeId);
            const activeNodes = new Set([center]);
            const activeLinks = new Set();

            state.rawData.links.forEach(function (e) {
                const s = normalizeId(e.source);
                const t = normalizeId(e.target);
                if (s === center || t === center) {
                    activeNodes.add(s);
                    activeNodes.add(t);
                    activeLinks.add(e._edgeKey);
                }
            });

            return { center: center, activeNodes: activeNodes, activeLinks: activeLinks };
        }

        function getHoverSets() {
            if (!state.hoveredNodeId || !state.rawData) return null;

            const center = String(state.hoveredNodeId);
            const hoverNodes = new Set([center]);
            const hoverLinks = new Set();

            state.rawData.links.forEach(function (e) {
                const s = normalizeId(e.source);
                const t = normalizeId(e.target);
                if (s === center || t === center) {
                    hoverNodes.add(s);
                    hoverNodes.add(t);
                    hoverLinks.add(e._edgeKey);
                }
            });

            return { center: center, hoverNodes: hoverNodes, hoverLinks: hoverLinks };
        }

        function buildStyledData() {
            const focus = getFocusSets();
            const hover = !focus ? getHoverSets() : null;

            const nodes = state.rawData.nodes.map(function (rawNode) {
                const id = String(rawNode.id);
                const text = rawNode.label || rawNode.id;
                const baseColor = getNodeColor(rawNode.group);

                let color = baseColor;
                let alpha = 0.94;
                let showShadow = false;
                let shadowColor = color;
                let showlabel = false;

                if (focus) {
                    if (id === focus.center) {
                        color = palette.focusNode;
                        alpha = 1;
                        showShadow = true;
                        shadowColor = palette.focusNode;
                        showlabel = true;
                    } else if (focus.activeNodes.has(id)) {
                        color = baseColor;
                        alpha = 0.98;
                        showlabel = true;
                    } else {
                        color = palette.dimNode;
                        alpha = 0.10;
                    }
                } else if (hover) {
                    if (id === hover.center) {
                        color = palette.hoverNode;
                        alpha = 1;
                        showShadow = true;
                        shadowColor = palette.hoverNode;
                        showlabel = true;
                    } else if (hover.hoverNodes.has(id)) {
                        alpha = 0.98;
                        showlabel = true;
                    }
                }

                const x = toFiniteNumber(rawNode.x);
                const y = toFiniteNumber(rawNode.y);

                const nodeData = {
                    id: rawNode.id,
                    label: text,
                    text: showlabel ? text : null,
                    group: rawNode.group,
                    shape: "circle",
                    size: config.nodeSize,
                    color: color,
                    fillColor: color,
                    borderColor: color,
                    borderWidth: 0,
                    alpha: alpha,
                    showShadow: showShadow,
                    shadowColor: shadowColor,
                    showlabel: showlabel,
                    draggable: true
                };

                if (x !== null) nodeData.x = x;
                if (y !== null) nodeData.y = y;

                return nodeData;
            });

            const links = state.rawData.links.map(function (rawLink) {
                let color = palette.edge;
                let alpha = 0.44;
                let lineWidth = config.edgeWidth;

                if (focus) {
                    if (focus.activeLinks.has(rawLink._edgeKey)) {
                        color = palette.focusEdge;
                        alpha = 1;
                        lineWidth = config.edgeWidth;
                    } else {
                        color = palette.edgeDim;
                        alpha = 0.035;
                        lineWidth = config.edgeWidth;
                    }
                } else if (hover) {
                    if (hover.hoverLinks.has(rawLink._edgeKey)) {
                        color = palette.hoverEdge;
                        alpha = 1;
                        lineWidth = config.edgeWidth;
                    } else {
                        color = palette.edge;
                        alpha = 0.22;
                        lineWidth = config.edgeWidth;
                    }
                }

                return {
                    id: rawLink.id,
                    __edgeKey: rawLink._edgeKey,
                    source: rawLink.source,
                    target: rawLink.target,
                    color: color,
                    strokeColor: color,
                    alpha: alpha,
                    lineWidth: lineWidth,
                    lineType: rawLink.lineType || "curver",
                    lineDash: rawLink.lineDash || [0],
                    showArrow: rawLink.showArrow !== false,
                    arrowSize: 0.6,
                    arrowsRadius: 6,
                    arrowsOffset: 2
                };
            });

            return { nodes: nodes, links: links };
        }

        function createGraphOptions() {
            return {
                node: {
                    label: {
                        show: false,
                        color: palette.label,
                        font: "18px Microsoft YaHei",
                        wrapText: false,
                        textPosition: "Middle_Center"
                    },
                    shape: "circle",
                    color: palette.predicate,
                    fillColor: palette.predicate,
                    borderColor: palette.predicate,
                    borderWidth: 0,
                    alpha: 1,
                    size: config.nodeSize,
                    showShadow: false
                },
                link: {
                    colorType: "defined",
                    color: palette.edge,
                    alpha: 0.44,
                    lineWidth: config.edgeWidth,
                    lineType: "curver",
                    lineDash: [0],
                    showArrow: true,
                    arrowSize: 0.6,
                    arrowsRadius: 6,
                    arrowsOffset: 2,
                    label: {
                        show: false,
                        color: palette.label,
                        font: "12px Microsoft YaHei"
                    }
                },
                highLightNeiber: false,
                wheelZoom: config.wheelZoom
            };
        }

        function getGraphNodes() {
            if (!state.graph) return [];
            const candidates = [
                state.graph.nodes,
                state.graph.nodeList,
                state.graph._nodes,
                state.graph.graph && state.graph.graph.nodes,
                state.graph.scene && state.graph.scene.nodes
            ];
            for (const arr of candidates) {
                if (Array.isArray(arr) && arr.length) return arr;
            }
            if (state.graph.scene && Array.isArray(state.graph.scene.childs)) {
                return state.graph.scene.childs.filter(function (x) {
                    return isNodeObject(x);
                });
            }
            return [];
        }

        function getGraphLinks() {
            if (!state.graph) return [];
            const candidates = [
                state.graph.links,
                state.graph.linkList,
                state.graph._links,
                state.graph.graph && state.graph.graph.links,
                state.graph.scene && state.graph.scene.links
            ];
            for (const arr of candidates) {
                if (Array.isArray(arr) && arr.length) return arr;
            }
            if (state.graph.scene && Array.isArray(state.graph.scene.childs)) {
                return state.graph.scene.childs.filter(function (x) {
                    return x && x.source != null && x.target != null;
                });
            }
            return [];
        }

        function getNodeByIdFromLive(id) {
            const sid = String(id);
            return getGraphNodes().find(function (n) {
                return String(n.id) === sid;
            }) || null;
        }

        function getCanvasElement() {
            if (!state.graph) return null;
            return state.graph.canvas ||
                (state.graph.stage && state.graph.stage.canvas) ||
                state.container.querySelector("canvas") ||
                null;
        }

        function getInteractiveTarget() {
            return getCanvasElement() || state.container;
        }

        function tagLiveLinksFromRawOrder() {
            const liveLinks = getGraphLinks();
            liveLinks.forEach(function (link, index) {
                const rawLink = state.rawData && state.rawData.links[index];
                link.__edgeKey = rawLink ? rawLink._edgeKey : ("__live_" + index);
            });
        }

        function refreshGraph() {
            if (!state.graph) return;
            const fns = ["refresh", "repaint", "paint", "render", "draw"];
            for (const name of fns) {
                if (typeof state.graph[name] === "function") {
                    try {
                        state.graph[name]();
                        return;
                    } catch (_) { }
                }
            }
            if (state.graph.scene && typeof state.graph.scene.paint === "function") {
                try {
                    state.graph.scene.paint();
                } catch (_) { }
            }
        }

        function centerGraph() {
            if (!state.graph) return;
            const fns = ["translateToCenter", "moveCenter", "center"];
            for (const name of fns) {
                if (typeof state.graph[name] === "function") {
                    try {
                        state.graph[name]();
                        return;
                    } catch (_) { }
                }
            }
        }

        function setGraphZoom(zoom) {
            if (!state.graph) return;

            const z = Number(zoom);
            if (!Number.isFinite(z) || z <= 0) return;

            const fns = ["setZoom", "zoomTo", "scaleTo"];
            for (const name of fns) {
                if (typeof state.graph[name] === "function") {
                    try {
                        state.graph[name](z);
                        refreshGraph();
                        return;
                    } catch (_) { }
                }
            }

            if (state.graph.stage) {
                if ("scaleX" in state.graph.stage) state.graph.stage.scaleX = z;
                if ("scaleY" in state.graph.stage) state.graph.stage.scaleY = z;
                if ("scale" in state.graph.stage) state.graph.stage.scale = z;
            }

            if (state.graph.scene) {
                if ("scaleX" in state.graph.scene) state.graph.scene.scaleX = z;
                if ("scaleY" in state.graph.scene) state.graph.scene.scaleY = z;
                if ("scale" in state.graph.scene) state.graph.scene.scale = z;
            }

            refreshGraph();
        }

        function panGraph(dx, dy) {
            if (!state.graph) return;

            const x = Number(dx) || 0;
            const y = Number(dy) || 0;

            const fns = ["translate", "panBy", "moveBy"];
            for (const name of fns) {
                if (typeof state.graph[name] === "function") {
                    try {
                        state.graph[name](x, y);
                        refreshGraph();
                        return;
                    } catch (_) { }
                }
            }

            if (state.graph.stage) {
                if ("translateX" in state.graph.stage) state.graph.stage.translateX += x;
                if ("translateY" in state.graph.stage) state.graph.stage.translateY += y;
                if ("x" in state.graph.stage) state.graph.stage.x += x;
                if ("y" in state.graph.stage) state.graph.stage.y += y;
            }

            if (state.graph.scene) {
                if ("translateX" in state.graph.scene) state.graph.scene.translateX += x;
                if ("translateY" in state.graph.scene) state.graph.scene.translateY += y;
                if ("x" in state.graph.scene) state.graph.scene.x += x;
                if ("y" in state.graph.scene) state.graph.scene.y += y;
            }

            refreshGraph();
        }

        function captureExactTransform() {
            if (!state.graph) return null;

            const keys = ["scaleX", "scaleY", "scale", "x", "y", "translateX", "translateY"];
            const out = {};

            if (state.graph.stage) {
                out.stage = {};
                keys.forEach(function (k) {
                    const v = toFiniteNumber(state.graph.stage[k]);
                    if (v !== null) out.stage[k] = v;
                });
            }

            if (state.graph.scene) {
                out.scene = {};
                keys.forEach(function (k) {
                    const v = toFiniteNumber(state.graph.scene[k]);
                    if (v !== null) out.scene[k] = v;
                });
            }

            return out;
        }

        function applyExactTransform(snapshot) {
            if (!state.graph || !snapshot) return false;

            const keys = ["scaleX", "scaleY", "scale", "x", "y", "translateX", "translateY"];
            let applied = false;

            if (snapshot.stage && state.graph.stage) {
                keys.forEach(function (k) {
                    if (snapshot.stage[k] != null && k in state.graph.stage) {
                        state.graph.stage[k] = snapshot.stage[k];
                        applied = true;
                    }
                });
            }

            if (snapshot.scene && state.graph.scene) {
                keys.forEach(function (k) {
                    if (snapshot.scene[k] != null && k in state.graph.scene) {
                        state.graph.scene[k] = snapshot.scene[k];
                        applied = true;
                    }
                });
            }

            if (applied) refreshGraph();
            return applied;
        }

        function applyInitialView() {
            const view = getCurrentView();
            if (!view) return;

            centerGraph();
            setGraphZoom(view.initialZoom);

            if (view.initialPanX || view.initialPanY) {
                panGraph(view.initialPanX, view.initialPanY);
            }

            refreshGraph();
        }

        function cancelAllSelected() {
            if (!state.graph) return;
            const fns = ["cancleAllSelected", "cancelAllSelected"];
            for (const name of fns) {
                if (typeof state.graph[name] === "function") {
                    try {
                        state.graph[name]();
                        return;
                    } catch (_) { }
                }
            }
        }

        function clearInternalGraphState() {
            if (!state.graph) return;

            cancelAllSelected();

            if (state.graph.scene) {
                state.graph.scene.currentElement = null;
                state.graph.scene.mouseOverelement = null;
                state.graph.scene.currentNode = null;
                state.graph.scene.currentLink = null;
            }

            state.graph.currentNode = null;
            state.graph.currentLink = null;
        }

        function stopLayout(recenter) {
            if (state.layoutRaf) {
                cancelAnimationFrame(state.layoutRaf);
                state.layoutRaf = 0;
            }
            state.layoutRunner = null;
            if (recenter) {
                centerGraph();
                refreshGraph();
            }
        }

        function instantiateGraph() {
            stopLayout(false);
            unbindPointerEvents();
            state.container.innerHTML = "";

            if (typeof window.VisGraph !== "function") {
                showMessage("VisGraph failed to load. Please make sure visgraph.min.js has been correctly included.");
                return false;
            }

            hideMessage();

            state.graph = new window.VisGraph(state.container, createGraphOptions());

            const data = buildStyledData();

            try {
                state.graph.drawData(data);
            } catch (err1) {
                try {
                    state.graph.drawData(data.nodes, data.links);
                } catch (err2) {
                    console.error("[UniDomainGraph] drawData failed:", err1, err2);
                    showMessage("Failed to render graph data. Please check the console for errors.");
                    return false;
                }
            }

            tagLiveLinksFromRawOrder();
            bindPointerEvents();
            return true;
        }

        function getVisibleGraphData() {
            if (!state.graph) return { nodes: [], links: [] };

            const viaVisible = safeCall("getVisibleData", state.graph);
            if (viaVisible && Array.isArray(viaVisible.nodes) && Array.isArray(viaVisible.links)) {
                return viaVisible;
            }

            const viaGraph = safeCall("getGraphData", state.graph);
            if (viaGraph && Array.isArray(viaGraph.nodes) && Array.isArray(viaGraph.links)) {
                return viaGraph;
            }

            return {
                nodes: getGraphNodes(),
                links: getGraphLinks()
            };
        }

        function getLiveNodeBoxSize(nodeStyle) {
            if (nodeStyle.shape === "rect" || nodeStyle.shape === "square") {
                const side = Number(nodeStyle.size) || 30;
                return { width: side, height: side, radius: side };
            }

            const diameter = Number(nodeStyle.size) || 30;
            return { width: diameter, height: diameter, radius: diameter };
        }

        function updateStylesOnly() {
            if (!state.graph || !state.rawData) return;

            const styled = buildStyledData();
            const realNodes = getGraphNodes();
            const realLinks = getGraphLinks();

            const nodeMap = new Map(styled.nodes.map(function (n) {
                return [String(n.id), n];
            }));

            const linkMap = new Map(styled.links.map(function (l) {
                return [String(l.__edgeKey), l];
            }));

            realNodes.forEach(function (node) {
                const s = nodeMap.get(String(node.id));
                if (!s) return;

                const box = getLiveNodeBoxSize(s);

                node.label = s.label;
                node.text = s.text;
                node.shape = s.shape;
                node.radius = box.radius;
                node.width = box.width;
                node.height = box.height;
                node.color = s.color;
                node.fillColor = s.fillColor;
                node.borderColor = s.borderColor;
                node.borderWidth = s.borderWidth;
                node.alpha = s.alpha;
                node.showShadow = s.showShadow;
                node.shadowColor = s.shadowColor;
                node.showlabel = s.showlabel;

                node.showSelected = false;
                node.selected = false;
                node.isMouseOver = false;
            });

            realLinks.forEach(function (link, index) {
                const rawLink = state.rawData.links[index];
                const key = link.__edgeKey || (rawLink && rawLink._edgeKey) || ("__live_" + index);
                link.__edgeKey = key;

                const s = linkMap.get(String(key));
                if (!s) return;

                link.strokeColor = s.strokeColor;
                link.alpha = s.alpha;
                link.lineWidth = s.lineWidth;
                link.lineType = s.lineType;
                link.lineDash = s.lineDash;
                link.showArrow = s.showArrow;
                link.arrowSize = 0.6;
                link.arrowsRadius = 6;
                link.arrowsOffset = 2;
                link.visible = true;
                link.showSelected = false;
                link.selected = false;
                link.isMouseOver = false;
            });

            refreshGraph();
        }

        function clientToScenePoint(clientX, clientY) {
            if (!state.graph || !state.graph.scene) return null;

            const canvas = getCanvasElement();
            if (!canvas) return null;

            const rect = canvas.getBoundingClientRect();
            if (clientX < rect.left || clientX > rect.right || clientY < rect.top || clientY > rect.bottom) {
                return null;
            }

            const localX = clientX - rect.left;
            const localY = clientY - rect.top;

            const scaleX = rect.width > 0 ? (canvas.width / rect.width) : 1;
            const scaleY = rect.height > 0 ? (canvas.height / rect.height) : 1;

            const x = localX * (Number.isFinite(scaleX) && scaleX > 0 ? scaleX : 1);
            const y = localY * (Number.isFinite(scaleY) && scaleY > 0 ? scaleY : 1);

            if (typeof state.graph.scene.toSceneEvent === "function") {
                const sceneEvent = state.graph.scene.toSceneEvent({ x: x, y: y, dx: 0, dy: 0 });
                return { x: sceneEvent.x, y: sceneEvent.y };
            }

            return { x: x, y: y };
        }

        function hitTestElementFromClient(clientX, clientY) {
            if (!state.graph || !state.graph.scene || typeof state.graph.scene.getElementByXY !== "function") return null;
            const pt = clientToScenePoint(clientX, clientY);
            if (!pt) return null;
            return state.graph.scene.getElementByXY(pt.x, pt.y);
        }

        function getNodeRadius(node) {
            return Number(node.radius || node.size || config.nodeSize || 30);
        }

        function isPointerNearNode(clientX, clientY, node, extraPadding) {
            const pt = clientToScenePoint(clientX, clientY);
            if (!pt || !node) return false;

            const nx = Number(node.cx != null ? node.cx : node.x);
            const ny = Number(node.cy != null ? node.cy : node.y);
            if (!Number.isFinite(nx) || !Number.isFinite(ny)) return false;

            const r = getNodeRadius(node) / 2 + (extraPadding || 0);
            const dx = pt.x - nx;
            const dy = pt.y - ny;
            return dx * dx + dy * dy <= r * r;
        }

        function findNearestNodeByClient(clientX, clientY, padding) {
            const pt = clientToScenePoint(clientX, clientY);
            if (!pt) return null;

            let best = null;
            let bestDist2 = Infinity;

            const nodes = getGraphNodes();
            for (const node of nodes) {
                const nx = Number(node.cx != null ? node.cx : node.x);
                const ny = Number(node.cy != null ? node.cy : node.y);
                if (!Number.isFinite(nx) || !Number.isFinite(ny)) continue;

                const r = getNodeRadius(node) / 2 + (padding || 0);
                const dx = pt.x - nx;
                const dy = pt.y - ny;
                const d2 = dx * dx + dy * dy;

                if (d2 <= r * r && d2 < bestDist2) {
                    best = node;
                    bestDist2 = d2;
                }
            }

            return best;
        }

        function resolveStableNodeIdFromClient(clientX, clientY) {
            if (state.hoveredNodeId) {
                const currentHoverNode = getNodeByIdFromLive(state.hoveredNodeId);
                if (currentHoverNode && isPointerNearNode(clientX, clientY, currentHoverNode, 12)) {
                    return String(currentHoverNode.id);
                }
            }

            if (state.focusedNodeId) {
                const currentFocusNode = getNodeByIdFromLive(state.focusedNodeId);
                if (currentFocusNode && isPointerNearNode(clientX, clientY, currentFocusNode, 12)) {
                    return String(currentFocusNode.id);
                }
            }

            const element = hitTestElementFromClient(clientX, clientY);
            if (isNodeObject(element)) return String(element.id);

            const nearest = findNearestNodeByClient(clientX, clientY, 10);
            if (nearest) return String(nearest.id);

            return null;
        }

        function syncHoverFromClient(clientX, clientY, force) {
            const now = nowMs();

            if (!force && now < state.hoverFreezeUntil) {
                return;
            }

            const nextHovered = resolveStableNodeIdFromClient(clientX, clientY);

            if (String(nextHovered) === String(state.hoveredNodeId)) {
                resetHoverCandidate();
                return;
            }

            if (String(nextHovered) !== String(state.hoverCandidateId)) {
                state.hoverCandidateId = nextHovered;
                state.hoverCandidateSince = now;
                return;
            }

            const delay = nextHovered ? 28 : 72;
            if (!force && (now - state.hoverCandidateSince) < delay) {
                return;
            }

            commitHoveredNode(nextHovered);
        }

        function onPointerMove(ev) {
            state.lastPointerClient = { x: ev.clientX, y: ev.clientY };

            if (state.pointerDown && state.downPos) {
                const dx = ev.clientX - state.downPos.x;
                const dy = ev.clientY - state.downPos.y;
                if (Math.abs(dx) + Math.abs(dy) > 4) {
                    state.pointerDragged = true;
                }
            }

            syncHoverFromClient(ev.clientX, ev.clientY, false);
        }

        function onPointerLeave() {
            resetHoverCandidate();
            commitHoveredNode(null);
        }

        function onPointerDown(ev) {
            state.pointerDown = true;
            state.pointerDragged = false;
            state.downPos = { x: ev.clientX, y: ev.clientY };
            state.lastPointerClient = { x: ev.clientX, y: ev.clientY };
        }

        function onPointerUp(ev) {
            state.pointerDown = false;
            state.downPos = null;
            if (ev) {
                state.lastPointerClient = { x: ev.clientX, y: ev.clientY };
            }
        }

        function setFocus(nodeId) {
            state.focusedNodeId = nodeId ? String(nodeId) : null;
            state.hoveredNodeId = state.focusedNodeId;
            state.hoverFreezeUntil = nowMs() + 120;
            resetHoverCandidate();
            clearInternalGraphState();
            updateStylesOnly();
        }

        function clearFocus() {
            state.focusedNodeId = null;
            state.hoveredNodeId = null;
            state.hoverFreezeUntil = nowMs() + 120;
            resetHoverCandidate();
            clearInternalGraphState();
            updateStylesOnly();
        }

        function onContainerClick(ev) {
            state.lastPointerClient = { x: ev.clientX, y: ev.clientY };

            if (state.pointerDragged) {
                state.pointerDragged = false;
                return;
            }

            const clickedNodeId = resolveStableNodeIdFromClient(ev.clientX, ev.clientY);
            if (clickedNodeId) {
                setFocus(clickedNodeId);
            } else {
                clearFocus();
            }
        }

        function bindPointerEvents() {
            const target = getInteractiveTarget();
            if (!target) return;

            if (state.eventsBound && state.boundTarget === target) return;

            if (state.eventsBound) {
                unbindPointerEvents();
            }

            target.addEventListener("mousemove", onPointerMove, true);
            target.addEventListener("mouseleave", onPointerLeave, true);
            target.addEventListener("mousedown", onPointerDown, true);
            target.addEventListener("mouseup", onPointerUp, true);
            target.addEventListener("click", onContainerClick, true);
            document.addEventListener("mouseup", onPointerUp, true);

            state.boundTarget = target;
            state.eventsBound = true;
        }

        function unbindPointerEvents() {
            if (!state.eventsBound || !state.boundTarget) return;

            state.boundTarget.removeEventListener("mousemove", onPointerMove, true);
            state.boundTarget.removeEventListener("mouseleave", onPointerLeave, true);
            state.boundTarget.removeEventListener("mousedown", onPointerDown, true);
            state.boundTarget.removeEventListener("mouseup", onPointerUp, true);
            state.boundTarget.removeEventListener("click", onContainerClick, true);
            document.removeEventListener("mouseup", onPointerUp, true);

            state.boundTarget = null;
            state.eventsBound = false;
        }

        function runOfficialArf() {
            state.layoutReady = false;
            stopLayout(false);

            if (!state.graph) return false;

            const LayoutFactoryCtor = window.LayoutFactory || window.layoutFactory || null;
            if (!LayoutFactoryCtor) {
                console.warn("[UniDomainGraph] LayoutFactory not found.");
                return false;
            }

            try {
                const graphData = getVisibleGraphData();
                const runner = new LayoutFactoryCtor(graphData).createLayout("arf");
                if (!runner) return false;

                const layoutCfg = {
                    neighberForce: config.layout.neighberForce,
                    attraction: config.layout.attraction,
                    forceScale: config.layout.forceScale
                };

                if (typeof runner.resetConfig === "function") {
                    runner.resetConfig(layoutCfg);
                } else {
                    runner.neighberForce = layoutCfg.neighberForce;
                    runner.attraction = layoutCfg.attraction;
                    runner.forceScale = layoutCfg.forceScale;
                    if (typeof runner.initAlgo === "function") {
                        runner.initAlgo();
                    }
                }

                state.layoutRunner = runner;
                state.layoutReady = true;

                let frame = 0;
                const maxFrames = 260;

                function loop() {
                    if (!state.layoutRunner) return;

                    try {
                        state.layoutRunner.runLayout();
                        refreshGraph();
                    } catch (err) {
                        console.error("[UniDomainGraph] ARF run failed:", err);
                        stopLayout(false);
                        return;
                    }

                    frame += 1;
                    if (frame < maxFrames) {
                        state.layoutRaf = requestAnimationFrame(loop);
                    } else {
                        stopLayout(false);
                        cacheCurrentViewState();
                        applySavedStateForCurrentView();
                        updateStylesOnly();
                    }
                }

                state.layoutRaf = requestAnimationFrame(loop);
                return true;
            } catch (err) {
                console.error("[UniDomainGraph] ARF init failed:", err);
                return false;
            }
        }

        function getLiveGraphDataWithPositions() {
            if (!state.graph || !state.rawData) return null;

            const liveNodes = getGraphNodes();
            const liveNodeMap = new Map(liveNodes.map(function (n) {
                return [String(n.id), n];
            }));

            const nodes = state.rawData.nodes.map(function (rawNode) {
                const live = liveNodeMap.get(String(rawNode.id));

                const x = toFiniteNumber(live && (live.x != null ? live.x : live.cx));
                const y = toFiniteNumber(live && (live.y != null ? live.y : live.cy));

                const out = {
                    id: rawNode.id,
                    label: rawNode.label || rawNode.id,
                    group: rawNode.group
                };

                if (x !== null) out.x = x;
                if (y !== null) out.y = y;

                return out;
            });

            const links = state.rawData.links.map(function (rawLink, index) {
                return {
                    id: rawLink.id || ("e_" + (index + 1)),
                    source: normalizeId(rawLink.source),
                    target: normalizeId(rawLink.target)
                };
            });

            return { nodes: nodes, links: links };
        }

        function cacheCurrentViewState() {
            const view = getCurrentView();
            if (!view || !state.rawData) return;

            const dataWithPositions = getLiveGraphDataWithPositions();
            const exactTransform = captureExactTransform();

            state.viewStates.set(view.id, {
                data: dataWithPositions || state.rawData,
                exactTransform: exactTransform,
                focusedNodeId: state.focusedNodeId
            });
        }

        function getSavedStateForCurrentView() {
            const view = getCurrentView();
            if (!view) return null;
            return state.viewStates.get(view.id) || null;
        }

        function applySavedStateForCurrentView() {
            const saved = getSavedStateForCurrentView();

            const restore = function () {
                let restored = false;

                if (saved && saved.exactTransform) {
                    restored = applyExactTransform(saved.exactTransform);
                }

                if (!restored) {
                    applyInitialView();
                }

                state.focusedNodeId = saved && saved.focusedNodeId ? String(saved.focusedNodeId) : null;
                state.hoveredNodeId = state.focusedNodeId;
                clearInternalGraphState();
                updateStylesOnly();
                refreshGraph();
            };

            restore();
            if (typeof requestAnimationFrame === "function") {
                requestAnimationFrame(restore);
            }
        }

        function rebuildGraphAndMaybeRunLayout() {
            const ok = instantiateGraph();
            if (!ok) return;

            const saved = getSavedStateForCurrentView();

            if (hasPresetPositions(state.rawData) || (saved && saved.data)) {
                stopLayout(false);
                state.layoutReady = true;
                applySavedStateForCurrentView();
                return;
            }

            if (config.runLayoutOnLoad) {
                runOfficialArf();
                return;
            }

            state.layoutReady = true;
            applyInitialView();
            clearInternalGraphState();
            updateStylesOnly();
            refreshGraph();
        }

        function renderWithData(newData) {
            if (!newData || !Array.isArray(newData.nodes) || !Array.isArray(newData.links)) {
                showMessage("No valid graph data was detected.");
                return;
            }

            state.rawData = normalizeGraphData(newData);
            state.hoveredNodeId = null;
            state.focusedNodeId = null;
            resetHoverCandidate();
            hideMessage();
            rebuildGraphAndMaybeRunLayout();
        }

        function updateSwitcherUI() {
            if (!state.views || state.views.length <= 1) {
                switcherEl.classList.add("hidden");
                return;
            }

            switcherEl.classList.remove("hidden");

            const view = getCurrentView();
            titleEl.textContent = view ? view.title : "";
            indexEl.textContent = (state.currentViewIndex + 1) + " / " + state.views.length;
        }

        function switchToView(index) {
            if (!state.views || state.views.length === 0) return;

            const nextIndex = ((index % state.views.length) + state.views.length) % state.views.length;
            if (nextIndex === state.currentViewIndex && state.rawData) return;

            cacheCurrentViewState();

            state.currentViewIndex = nextIndex;
            updateSwitcherUI();

            const view = getCurrentView();
            const saved = state.viewStates.get(view.id);
            const dataToUse = saved && saved.data ? saved.data : view.data;

            renderWithData(dataToUse);
        }

        function switchPrev() {
            switchToView(state.currentViewIndex - 1);
        }

        function switchNext() {
            switchToView(state.currentViewIndex + 1);
        }

        function downloadTextFile(filename, text, mimeType) {
            const blob = new Blob([text], {
                type: mimeType || "text/plain;charset=utf-8"
            });
            const url = URL.createObjectURL(blob);

            const a = document.createElement("a");
            a.href = url;
            a.download = filename;
            document.body.appendChild(a);
            a.click();
            a.remove();

            setTimeout(function () {
                URL.revokeObjectURL(url);
            }, 0);
        }

        function downloadCurrentLayoutJs(filename, globalVarName) {
            const graphData = getLiveGraphDataWithPositions();
            if (!graphData) {
                console.warn("[UniDomainGraph] No graph data to export.");
                return;
            }

            const name = globalVarName || "GRAPH_DATA";
            const jsText = "window." + name + " = " + JSON.stringify(graphData, null, 2) + ";\n";
            downloadTextFile(filename || "graph_data_fixed.js", jsText, "application/javascript;charset=utf-8");
        }

        function destroy() {
            cacheCurrentViewState();
            stopLayout(false);
            unbindPointerEvents();
            if (switcherEl && switcherEl.parentNode) {
                switcherEl.parentNode.removeChild(switcherEl);
            }
            mount.innerHTML = "";
        }

        prevBtn.addEventListener("click", switchPrev);
        nextBtn.addEventListener("click", switchNext);

        const api = {
            renderWithData: renderWithData,
            setData: renderWithData,
            clearFocus: clearFocus,
            runLayout: runOfficialArf,
            getDataWithPositions: getLiveGraphDataWithPositions,
            downloadCurrentLayoutJs: downloadCurrentLayoutJs,
            destroy: destroy,

            switchToView: switchToView,
            switchPrev: switchPrev,
            switchNext: switchNext,
            getCurrentViewIndex: function () {
                return state.currentViewIndex;
            },
            saveCurrentViewState: cacheCurrentViewState
        };

        updateSwitcherUI();

        const firstView = getCurrentView();
        if (firstView && firstView.data) {
            renderWithData(firstView.data);
        } else {
            showMessage("No graph data was provided.");
        }

        return api;
    }

    window.initUniDomainGraph = initUniDomainGraph;
})();