(() => {
  "use strict";
  if (window.__ytBlockSubsInstalled) return;
  window.__ytBlockSubsInstalled = true;

  function isTimedTextUrl(url) {
    if (typeof url !== "string") return false;
    return url.includes("/api/timedtext") && url.includes("fmt=json3");
  }

  function hasRollingOrWordOffsets(events) {
    for (let i = 0; i < events.length; i++) {
      const ev = events[i];
      if (!ev) continue;
      if (ev.aAppend === 1) return true;
      if (Array.isArray(ev.segs)) {
        for (let j = 0; j < ev.segs.length; j++) {
          if (ev.segs[j] && typeof ev.segs[j].tOffsetMs === "number") {
            return true;
          }
        }
      }
    }
    return false;
  }

  function transformTimedText(raw) {
    if (typeof raw !== "string" || raw.length < 20) return raw;
    let data;
    try {
      data = JSON.parse(raw);
    } catch {
      return raw;
    }
    if (!data || !Array.isArray(data.events) || !hasRollingOrWordOffsets(data.events)) {
      return raw;
    }

    const cleaned = [];
    for (let i = 0; i < data.events.length; i++) {
      const ev = data.events[i];
      if (!ev || !Array.isArray(ev.segs)) continue;

      let text = "";
      for (let j = 0; j < ev.segs.length; j++) {
        const s = ev.segs[j];
        if (s && typeof s.utf8 === "string") text += s.utf8;
      }
      const trimmed = text.replace(/\s+/g, " ").trim();
      if (!trimmed) continue;

      const copy = Object.assign({}, ev);
      delete copy.aAppend;
      delete copy.wWinId;
      copy.segs = [{ utf8: trimmed }];
      cleaned.push(copy);
    }

    // Prevent consecutive block cues from overlapping/stacking awkwardly
    for (let i = 0; i < cleaned.length - 1; i++) {
      const cur = cleaned[i];
      const nxt = cleaned[i + 1];
      if (typeof cur.tStartMs === "number" && typeof nxt.tStartMs === "number") {
        const gap = nxt.tStartMs - cur.tStartMs;
        if (gap > 150) {
          const dur = typeof cur.dDurationMs === "number" ? cur.dDurationMs : gap;
          cur.dDurationMs = Math.min(dur, gap);
        }
      }
    }

    data.events = cleaned;
    try {
      return JSON.stringify(data);
    } catch {
      return raw;
    }
  }

  // 1. Patch window.fetch
  const origFetch = window.fetch;
  if (typeof origFetch === "function") {
    window.fetch = function (input, init) {
      const url = typeof input === "string" ? input : (input && input.url) || "";
      const promise = origFetch.apply(this, arguments);
      if (!isTimedTextUrl(url)) return promise;
      return promise.then(async (resp) => {
        try {
          const text = await resp.clone().text();
          const out = transformTimedText(text);
          if (out === text) return resp;
          const headers = new Headers(resp.headers);
          headers.delete("content-length");
          return new Response(out, {
            status: resp.status,
            statusText: resp.statusText,
            headers,
          });
        } catch {
          return resp;
        }
      });
    };
  }

  // 2. Patch XMLHttpRequest (YouTube's primary timedtext loader on desktop)
  const origOpen = XMLHttpRequest.prototype.open;
  const respTextDesc = Object.getOwnPropertyDescriptor(XMLHttpRequest.prototype, "responseText");
  const respDesc = Object.getOwnPropertyDescriptor(XMLHttpRequest.prototype, "response");

  XMLHttpRequest.prototype.open = function (method, url) {
    this.__ytBlockUrl = typeof url === "string" ? url : String(url || "");
    this.__ytBlockCache = undefined;
    return origOpen.apply(this, arguments);
  };

  function getTransformedXhr(xhr, origGetter) {
    const raw = origGetter.call(xhr);
    if (!isTimedTextUrl(xhr.__ytBlockUrl) || typeof raw !== "string") return raw;
    if (xhr.readyState !== 4) return raw;
    if (xhr.__ytBlockCache === undefined) {
      xhr.__ytBlockCache = transformTimedText(raw);
    }
    return xhr.__ytBlockCache;
  }

  if (respTextDesc && respTextDesc.get) {
    Object.defineProperty(XMLHttpRequest.prototype, "responseText", {
      configurable: true,
      get() {
        return getTransformedXhr(this, respTextDesc.get);
      },
    });
  }
  if (respDesc && respDesc.get) {
    Object.defineProperty(XMLHttpRequest.prototype, "response", {
      configurable: true,
      get() {
        if (this.responseType === "" || this.responseType === "text") {
          return getTransformedXhr(this, respDesc.get);
        }
        return respDesc.get.call(this);
      },
    });
  }
})();
