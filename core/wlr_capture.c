/* Persistent wlroots Wayland region screencopy helper (zero-fork "perm grim").
 *
 * Keeps a single Wayland display connection + reusable memfd wl_shm_buffer
 * alive across frames, capturing screen rectangles via
 * `zwlr_screencopy_manager_v1.capture_output_region` directly into BGRA memory.
 *
 * Self-contained C11: loads `libwayland-client.so.0` via `dlopen` so it builds
 * with plain `gcc -O2 -shared -fPIC wlr_capture.c -o libwlr_capture.so -ldl`
 * without requiring `libwayland-dev` headers or `wayland-scanner`.
 */

#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <poll.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

/* ---- Minimal stable Wayland client ABI ---------------------------------- */

struct wl_display;
struct wl_proxy;
struct wl_interface;

struct wl_message {
    const char *name;
    const char *signature;
    const struct wl_interface **types;
};

struct wl_interface {
    const char *name;
    int version;
    int method_count;
    const struct wl_message *methods;
    int event_count;
    const struct wl_message *events;
};

#define WL_MARSHAL_FLAG_DESTROY (1u << 0)

#define WL_SHM_FORMAT_ARGB8888 0u
#define WL_SHM_FORMAT_XRGB8888 1u
#define WL_SHM_FORMAT_ABGR8888 0x34324241u
#define WL_SHM_FORMAT_XBGR8888 0x34324258u

typedef struct wl_display *(*fn_display_connect)(const char *);
typedef void (*fn_display_disconnect)(struct wl_display *);
typedef int (*fn_display_roundtrip)(struct wl_display *);
typedef int (*fn_display_dispatch_pending)(struct wl_display *);
typedef int (*fn_display_flush)(struct wl_display *);
typedef int (*fn_display_get_fd)(struct wl_display *);
typedef int (*fn_display_prepare_read)(struct wl_display *);
typedef int (*fn_display_read_events)(struct wl_display *);
typedef void (*fn_display_cancel_read)(struct wl_display *);
typedef struct wl_proxy *(*fn_proxy_marshal_flags)(
    struct wl_proxy *, uint32_t, const struct wl_interface *,
    uint32_t, uint32_t, ...);
typedef uint32_t (*fn_proxy_get_version)(struct wl_proxy *);
typedef int (*fn_proxy_add_listener)(struct wl_proxy *, void (**)(void), void *);
typedef void (*fn_proxy_destroy)(struct wl_proxy *);

static struct {
    void *handle;
    int ready;
    fn_display_connect display_connect;
    fn_display_disconnect display_disconnect;
    fn_display_roundtrip display_roundtrip;
    fn_display_dispatch_pending display_dispatch_pending;
    fn_display_flush display_flush;
    fn_display_get_fd display_get_fd;
    fn_display_prepare_read display_prepare_read;
    fn_display_read_events display_read_events;
    fn_display_cancel_read display_cancel_read;
    fn_proxy_marshal_flags proxy_marshal_flags;
    fn_proxy_get_version proxy_get_version;
    fn_proxy_add_listener proxy_add_listener;
    fn_proxy_destroy proxy_destroy;
    const struct wl_interface *registry_iface;
    const struct wl_interface *shm_iface;
    const struct wl_interface *shm_pool_iface;
    const struct wl_interface *buffer_iface;
    const struct wl_interface *output_iface;
} W;

/* ---- Protocol interface definitions (v1 screencopy + v2 xdg-output) ----- */

static struct wl_interface zwlr_screencopy_frame_v1_iface;
static struct wl_interface zwlr_screencopy_manager_v1_iface;
static struct wl_interface zxdg_output_v1_iface;
static struct wl_interface zxdg_output_manager_v1_iface;

static const struct wl_interface *null_types[8] = {0};
static const struct wl_interface *sc_capture_types[3] = {0};
static const struct wl_interface *sc_region_types[7] = {0};
static const struct wl_interface *sc_copy_types[1] = {0};
static const struct wl_interface *xdg_get_types[2] = {0};

static const struct wl_message sc_mgr_requests[3] = {
    { "capture_output", "nio", sc_capture_types },
    { "capture_output_region", "nioiiii", sc_region_types },
    { "destroy", "", null_types },
};

static const struct wl_message sc_frame_requests[2] = {
    { "copy", "o", sc_copy_types },
    { "destroy", "", null_types },
};

static const struct wl_message sc_frame_events[4] = {
    { "buffer", "uuuu", null_types },
    { "flags", "u", null_types },
    { "ready", "uuu", null_types },
    { "failed", "", null_types },
};

static const struct wl_message xdg_mgr_requests[2] = {
    { "destroy", "", null_types },
    { "get_xdg_output", "no", xdg_get_types },
};

static const struct wl_message xdg_out_requests[1] = {
    { "destroy", "", null_types },
};

static const struct wl_message xdg_out_events[5] = {
    { "logical_position", "ii", null_types },
    { "logical_size", "ii", null_types },
    { "done", "", null_types },
    { "name", "2s", null_types },
    { "description", "2s", null_types },
};

static int ensure_wayland_loaded(void) {
    if (W.ready)
        return 0;
    void *h = dlopen("libwayland-client.so.0", RTLD_LAZY | RTLD_LOCAL);
    if (!h)
        return -1;

#define LOAD_SYM(dst, sym) do { \
    *(void **)(&(dst)) = dlsym(h, sym); \
    if (!(dst)) { dlclose(h); return -1; } \
} while (0)

    LOAD_SYM(W.display_connect, "wl_display_connect");
    LOAD_SYM(W.display_disconnect, "wl_display_disconnect");
    LOAD_SYM(W.display_roundtrip, "wl_display_roundtrip");
    LOAD_SYM(W.display_dispatch_pending, "wl_display_dispatch_pending");
    LOAD_SYM(W.display_flush, "wl_display_flush");
    LOAD_SYM(W.display_get_fd, "wl_display_get_fd");
    LOAD_SYM(W.display_prepare_read, "wl_display_prepare_read");
    LOAD_SYM(W.display_read_events, "wl_display_read_events");
    LOAD_SYM(W.display_cancel_read, "wl_display_cancel_read");
    LOAD_SYM(W.proxy_marshal_flags, "wl_proxy_marshal_flags");
    LOAD_SYM(W.proxy_get_version, "wl_proxy_get_version");
    LOAD_SYM(W.proxy_add_listener, "wl_proxy_add_listener");
    LOAD_SYM(W.proxy_destroy, "wl_proxy_destroy");
    LOAD_SYM(W.registry_iface, "wl_registry_interface");
    LOAD_SYM(W.shm_iface, "wl_shm_interface");
    LOAD_SYM(W.shm_pool_iface, "wl_shm_pool_interface");
    LOAD_SYM(W.buffer_iface, "wl_buffer_interface");
    LOAD_SYM(W.output_iface, "wl_output_interface");
#undef LOAD_SYM

    zwlr_screencopy_frame_v1_iface = (struct wl_interface){
        "zwlr_screencopy_frame_v1", 1, 2, sc_frame_requests, 4, sc_frame_events
    };
    zwlr_screencopy_manager_v1_iface = (struct wl_interface){
        "zwlr_screencopy_manager_v1", 1, 3, sc_mgr_requests, 0, NULL
    };
    zxdg_output_v1_iface = (struct wl_interface){
        "zxdg_output_v1", 2, 1, xdg_out_requests, 5, xdg_out_events
    };
    zxdg_output_manager_v1_iface = (struct wl_interface){
        "zxdg_output_manager_v1", 2, 2, xdg_mgr_requests, 0, NULL
    };

    sc_capture_types[0] = &zwlr_screencopy_frame_v1_iface;
    sc_capture_types[2] = W.output_iface;
    sc_region_types[0] = &zwlr_screencopy_frame_v1_iface;
    sc_region_types[2] = W.output_iface;
    sc_copy_types[0] = W.buffer_iface;
    xdg_get_types[0] = &zxdg_output_v1_iface;
    xdg_get_types[1] = W.output_iface;

    W.handle = h;
    W.ready = 1;
    return 0;
}

/* ---- Capturer state ----------------------------------------------------- */

#define MAX_OUTPUTS 16

struct output_info {
    uint32_t global_name;
    struct wl_proxy *wl_output;
    struct wl_proxy *xdg_output;
    int32_t gx, gy, mode_w, mode_h, scale;
    int32_t lx, ly, lw, lh;
    int has_xdg_pos, has_xdg_size;
};

struct wlr_capturer {
    struct wl_display *display;
    struct wl_proxy *registry;
    struct wl_proxy *shm;
    struct wl_proxy *sc_mgr;
    struct wl_proxy *xdg_mgr;

    struct output_info outputs[MAX_OUTPUTS];
    int n_outputs;

    /* Reusable shared-memory buffer */
    int shm_fd;
    uint8_t *shm_map;
    size_t shm_size;
    struct wl_proxy *shm_pool;
    struct wl_proxy *wl_buf;
    uint32_t buf_fmt, buf_w, buf_h, buf_stride;
};

/* ---- Output & registry listeners ---------------------------------------- */

static void out_geometry(void *data, struct wl_proxy *o, int32_t x, int32_t y,
                         int32_t pw, int32_t ph, int32_t sub,
                         const char *make, const char *model, int32_t tr) {
    (void)o; (void)pw; (void)ph; (void)sub; (void)make; (void)model; (void)tr;
    struct output_info *oi = data;
    oi->gx = x;
    oi->gy = y;
}

static void out_mode(void *data, struct wl_proxy *o, uint32_t flags,
                     int32_t w, int32_t h, int32_t refresh) {
    (void)o; (void)refresh;
    struct output_info *oi = data;
    if (flags & 0x1u) { /* WL_OUTPUT_MODE_CURRENT */
        oi->mode_w = w;
        oi->mode_h = h;
    }
}

static void out_done(void *data, struct wl_proxy *o) { (void)data; (void)o; }

static void out_scale(void *data, struct wl_proxy *o, int32_t factor) {
    (void)o;
    struct output_info *oi = data;
    if (factor > 0)
        oi->scale = factor;
}

static void out_name(void *data, struct wl_proxy *o, const char *n) { (void)data; (void)o; (void)n; }
static void out_desc(void *data, struct wl_proxy *o, const char *d) { (void)data; (void)o; (void)d; }

static void (*output_listener[6])(void) = {
    (void (*)(void))out_geometry,
    (void (*)(void))out_mode,
    (void (*)(void))out_done,
    (void (*)(void))out_scale,
    (void (*)(void))out_name,
    (void (*)(void))out_desc,
};

static void xdg_logical_pos(void *data, struct wl_proxy *x, int32_t lx, int32_t ly) {
    (void)x;
    struct output_info *oi = data;
    oi->lx = lx;
    oi->ly = ly;
    oi->has_xdg_pos = 1;
}

static void xdg_logical_size(void *data, struct wl_proxy *x, int32_t lw, int32_t lh) {
    (void)x;
    struct output_info *oi = data;
    oi->lw = lw;
    oi->lh = lh;
    oi->has_xdg_size = 1;
}

static void xdg_done(void *data, struct wl_proxy *x) { (void)data; (void)x; }
static void xdg_name(void *data, struct wl_proxy *x, const char *n) { (void)data; (void)x; (void)n; }
static void xdg_desc(void *data, struct wl_proxy *x, const char *d) { (void)data; (void)x; (void)d; }

static void (*xdg_output_listener[5])(void) = {
    (void (*)(void))xdg_logical_pos,
    (void (*)(void))xdg_logical_size,
    (void (*)(void))xdg_done,
    (void (*)(void))xdg_name,
    (void (*)(void))xdg_desc,
};

static struct wl_proxy *registry_bind(struct wl_proxy *reg, uint32_t name,
                                      const struct wl_interface *iface, uint32_t ver) {
    return W.proxy_marshal_flags(reg, 0, iface, ver, 0, name, iface->name, ver, NULL);
}

static void shm_format_noop(void *data, struct wl_proxy *s, uint32_t fmt) {
    (void)data; (void)s; (void)fmt;
}
static void (*shm_listener[1])(void) = { (void (*)(void))shm_format_noop };

static void buf_release_noop(void *data, struct wl_proxy *b) {
    (void)data; (void)b;
}
static void (*buffer_listener[1])(void) = { (void (*)(void))buf_release_noop };

static void reg_global(void *data, struct wl_proxy *reg, uint32_t name,
                       const char *iface, uint32_t version) {
    struct wlr_capturer *c = data;
    if (strcmp(iface, "wl_shm") == 0 && !c->shm) {
        c->shm = registry_bind(reg, name, W.shm_iface, 1);
        if (c->shm)
            W.proxy_add_listener(c->shm, shm_listener, NULL);
    } else if (strcmp(iface, "zwlr_screencopy_manager_v1") == 0 && !c->sc_mgr) {
        c->sc_mgr = registry_bind(reg, name, &zwlr_screencopy_manager_v1_iface, 1);
    } else if (strcmp(iface, "zxdg_output_manager_v1") == 0 && !c->xdg_mgr) {
        uint32_t v = version >= 2 ? 2 : 1;
        c->xdg_mgr = registry_bind(reg, name, &zxdg_output_manager_v1_iface, v);
    } else if (strcmp(iface, "wl_output") == 0 && c->n_outputs < MAX_OUTPUTS) {
        uint32_t v = version >= 3 ? 3 : (version >= 2 ? 2 : 1);
        struct output_info *oi = &c->outputs[c->n_outputs++];
        memset(oi, 0, sizeof(*oi));
        oi->global_name = name;
        oi->scale = 1;
        oi->wl_output = registry_bind(reg, name, W.output_iface, v);
        W.proxy_add_listener(oi->wl_output, output_listener, oi);
    }
}

static void reg_global_remove(void *data, struct wl_proxy *reg, uint32_t name) {
    (void)reg;
    struct wlr_capturer *c = data;
    for (int i = 0; i < c->n_outputs; i++) {
        if (c->outputs[i].global_name == name) {
            /* Mark output invalid so caller reconnects cleanly on topology change */
            c->outputs[i].lw = 0;
            c->outputs[i].lh = 0;
            c->outputs[i].mode_w = 0;
            c->outputs[i].mode_h = 0;
        }
    }
}

static void (*registry_listener[2])(void) = {
    (void (*)(void))reg_global,
    (void (*)(void))reg_global_remove,
};

/* ---- Frame listener & non-blocking event pump --------------------------- */

struct frame_state {
    uint32_t fmt, w, h, stride, flags;
    volatile int got_buffer;
    volatile int done;   /* 1 = ready, -1 = failed */
};

static void frame_buffer(void *data, struct wl_proxy *f, uint32_t fmt,
                         uint32_t w, uint32_t h, uint32_t stride) {
    (void)f;
    struct frame_state *st = data;
    /* Prefer 4-byte RGB/BGR formats; overwrite only if unset or upgrading to XRGB/ARGB */
    if (!st->got_buffer || fmt == WL_SHM_FORMAT_XRGB8888 || fmt == WL_SHM_FORMAT_ARGB8888) {
        st->fmt = fmt;
        st->w = w;
        st->h = h;
        st->stride = stride;
        st->got_buffer = 1;
    }
}

static void frame_flags(void *data, struct wl_proxy *f, uint32_t flags) {
    (void)f;
    struct frame_state *st = data;
    st->flags = flags;
}

static void frame_ready(void *data, struct wl_proxy *f,
                        uint32_t s_hi, uint32_t s_lo, uint32_t nsec) {
    (void)f; (void)s_hi; (void)s_lo; (void)nsec;
    struct frame_state *st = data;
    st->done = 1;
}

static void frame_failed(void *data, struct wl_proxy *f) {
    (void)f;
    struct frame_state *st = data;
    st->done = -1;
}

static void (*frame_listener[4])(void) = {
    (void (*)(void))frame_buffer,
    (void (*)(void))frame_flags,
    (void (*)(void))frame_ready,
    (void (*)(void))frame_failed,
};

static int pump_until(struct wl_display *dpy, volatile int *flag, int timeout_ms) {
    int fd = W.display_get_fd(dpy);
    while (!*flag) {
        while (W.display_prepare_read(dpy) != 0) {
            if (W.display_dispatch_pending(dpy) < 0)
                return -1;
            if (*flag)
                return 0;
        }
        if (W.display_flush(dpy) < 0 && errno != EAGAIN) {
            W.display_cancel_read(dpy);
            return -1;
        }
        struct pollfd pfd = { .fd = fd, .events = POLLIN, .revents = 0 };
        int pr = poll(&pfd, 1, timeout_ms);
        if (pr <= 0) {
            W.display_cancel_read(dpy);
            return -1;
        }
        if (W.display_read_events(dpy) < 0)
            return -1;
        if (W.display_dispatch_pending(dpy) < 0)
            return -1;
    }
    return 0;
}

static void free_shm_buffer(struct wlr_capturer *c) {
    if (c->wl_buf) {
        W.proxy_marshal_flags(c->wl_buf, 0, NULL, W.proxy_get_version(c->wl_buf), WL_MARSHAL_FLAG_DESTROY);
        c->wl_buf = NULL;
    }
    if (c->shm_pool) {
        W.proxy_marshal_flags(c->shm_pool, 1, NULL, W.proxy_get_version(c->shm_pool), WL_MARSHAL_FLAG_DESTROY);
        c->shm_pool = NULL;
    }
    if (c->shm_map && c->shm_map != MAP_FAILED) {
        munmap(c->shm_map, c->shm_size);
        c->shm_map = NULL;
    }
    if (c->shm_fd >= 0) {
        close(c->shm_fd);
        c->shm_fd = -1;
    }
    c->shm_size = 0;
    c->buf_w = c->buf_h = c->buf_stride = c->buf_fmt = 0;
}

static int ensure_shm_buffer(struct wlr_capturer *c, uint32_t fmt,
                             uint32_t w, uint32_t h, uint32_t stride) {
    if (c->wl_buf && c->buf_fmt == fmt && c->buf_w == w &&
        c->buf_h == h && c->buf_stride == stride) {
        return 0;
    }
    free_shm_buffer(c);
    size_t sz = (size_t)stride * (size_t)h;
    if (sz == 0 || sz > 64u * 1024u * 1024u)
        return -1;
    int fd = memfd_create("wlr_sub_shm", MFD_CLOEXEC);
    if (fd < 0)
        return -1;
    if (ftruncate(fd, (off_t)sz) < 0) {
        close(fd);
        return -1;
    }
    uint8_t *map = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) {
        close(fd);
        return -1;
    }
    struct wl_proxy *pool = W.proxy_marshal_flags(
        c->shm, 0, W.shm_pool_iface, W.proxy_get_version(c->shm),
        0, NULL, fd, (int32_t)sz);
    if (!pool) {
        munmap(map, sz);
        close(fd);
        return -1;
    }
    struct wl_proxy *buf = W.proxy_marshal_flags(
        pool, 0, W.buffer_iface, W.proxy_get_version(pool),
        0, NULL, 0, (int32_t)w, (int32_t)h, (int32_t)stride, fmt);
    if (!buf) {
        W.proxy_marshal_flags(pool, 1, NULL, W.proxy_get_version(pool), WL_MARSHAL_FLAG_DESTROY);
        munmap(map, sz);
        close(fd);
        return -1;
    }
    W.proxy_add_listener(buf, buffer_listener, NULL);
    c->shm_fd = fd;
    c->shm_map = map;
    c->shm_size = sz;
    c->shm_pool = pool;
    c->wl_buf = buf;
    c->buf_fmt = fmt;
    c->buf_w = w;
    c->buf_h = h;
    c->buf_stride = stride;
    return 0;
}

/* ---- Public C API exported to Python ctypes ----------------------------- */

void wlr_capturer_close(struct wlr_capturer *c) {
    if (!c)
        return;
    free_shm_buffer(c);
    for (int i = 0; i < c->n_outputs; i++) {
        if (c->outputs[i].xdg_output) {
            W.proxy_marshal_flags(c->outputs[i].xdg_output, 0, NULL,
                                  W.proxy_get_version(c->outputs[i].xdg_output),
                                  WL_MARSHAL_FLAG_DESTROY);
        }
        if (c->outputs[i].wl_output) {
            if (W.proxy_get_version(c->outputs[i].wl_output) >= 3) {
                W.proxy_marshal_flags(c->outputs[i].wl_output, 0, NULL,
                                      W.proxy_get_version(c->outputs[i].wl_output),
                                      WL_MARSHAL_FLAG_DESTROY);
            } else {
                W.proxy_destroy(c->outputs[i].wl_output);
            }
        }
    }
    if (c->xdg_mgr)
        W.proxy_marshal_flags(c->xdg_mgr, 0, NULL, W.proxy_get_version(c->xdg_mgr), WL_MARSHAL_FLAG_DESTROY);
    if (c->sc_mgr)
        W.proxy_marshal_flags(c->sc_mgr, 2, NULL, W.proxy_get_version(c->sc_mgr), WL_MARSHAL_FLAG_DESTROY);
    if (c->shm)
        W.proxy_destroy(c->shm);
    if (c->registry)
        W.proxy_destroy(c->registry);
    if (c->display) {
        W.display_flush(c->display);
        W.display_disconnect(c->display);
    }
    free(c);
}

struct wlr_capturer *wlr_capturer_open(void) {
    if (ensure_wayland_loaded() < 0)
        return NULL;
    struct wl_display *dpy = W.display_connect(NULL);
    if (!dpy)
        return NULL;

    struct wlr_capturer *c = calloc(1, sizeof(*c));
    if (!c) {
        W.display_disconnect(dpy);
        return NULL;
    }
    c->display = dpy;
    c->shm_fd = -1;

    /* wl_display opcode 1 = get_registry (signature "n") */
    c->registry = W.proxy_marshal_flags(
        (struct wl_proxy *)dpy, 1, W.registry_iface, 1, 0, NULL);
    if (!c->registry) {
        wlr_capturer_close(c);
        return NULL;
    }
    W.proxy_add_listener(c->registry, registry_listener, c);
    if (W.display_roundtrip(dpy) < 0 || !c->shm || !c->sc_mgr || c->n_outputs == 0) {
        wlr_capturer_close(c);
        return NULL;
    }

    if (c->xdg_mgr) {
        for (int i = 0; i < c->n_outputs; i++) {
            struct output_info *oi = &c->outputs[i];
            oi->xdg_output = W.proxy_marshal_flags(
                c->xdg_mgr, 1, &zxdg_output_v1_iface,
                W.proxy_get_version(c->xdg_mgr), 0, NULL, oi->wl_output);
            if (oi->xdg_output)
                W.proxy_add_listener(oi->xdg_output, xdg_output_listener, oi);
        }
    }
    if (W.display_roundtrip(dpy) < 0) {
        wlr_capturer_close(c);
        return NULL;
    }

    for (int i = 0; i < c->n_outputs; i++) {
        struct output_info *oi = &c->outputs[i];
        if (!oi->has_xdg_pos) {
            oi->lx = oi->gx;
            oi->ly = oi->gy;
        }
        if (!oi->has_xdg_size) {
            int32_t sc = oi->scale > 0 ? oi->scale : 1;
            oi->lw = oi->mode_w / sc;
            oi->lh = oi->mode_h / sc;
        }
    }
    return c;
}

/* Capture desktop logical region (x, y, w, h) into tight BGRA rows (`out_bgra`).
 * Returns:
 *   0  on success (writes actual pixel dimensions to *out_w, *out_h)
 *  -2  if region spans multiple monitors or buffer is too small (fallback to grim)
 *  -1  on protocol/connection error (caller should reopen or fallback)
 */
int wlr_capturer_grab(struct wlr_capturer *c,
                      int32_t x, int32_t y, int32_t w, int32_t h,
                      uint8_t *out_bgra, size_t max_bytes,
                      int32_t *out_w, int32_t *out_h) {
    if (!c || !c->display || !c->sc_mgr || w <= 0 || h <= 0 || !out_bgra)
        return -1;

    struct output_info *target = NULL;
    for (int i = 0; i < c->n_outputs; i++) {
        struct output_info *oi = &c->outputs[i];
        if (oi->lw <= 0 || oi->lh <= 0)
            continue;
        if (x >= oi->lx && y >= oi->ly &&
            x + w <= oi->lx + oi->lw && y + h <= oi->ly + oi->lh) {
            target = oi;
            break;
        }
    }
    if (!target)
        return -2;

    struct frame_state st;
    memset(&st, 0, sizeof(st));

    struct wl_proxy *frame = W.proxy_marshal_flags(
        c->sc_mgr, 1, &zwlr_screencopy_frame_v1_iface,
        W.proxy_get_version(c->sc_mgr), 0, NULL,
        0 /* overlay_cursor = 0 */, target->wl_output,
        x - target->lx, y - target->ly, w, h);
    if (!frame)
        return -1;

    W.proxy_add_listener(frame, frame_listener, &st);
    if (pump_until(c->display, &st.got_buffer, 500) < 0 || !st.got_buffer) {
        W.proxy_marshal_flags(frame, 1, NULL, W.proxy_get_version(frame), WL_MARSHAL_FLAG_DESTROY);
        return -1;
    }

    int is_bgrx = (st.fmt == WL_SHM_FORMAT_XRGB8888 || st.fmt == WL_SHM_FORMAT_ARGB8888);
    int is_rgbx = (st.fmt == WL_SHM_FORMAT_XBGR8888 || st.fmt == WL_SHM_FORMAT_ABGR8888);
    if (!is_bgrx && !is_rgbx) {
        W.proxy_marshal_flags(frame, 1, NULL, W.proxy_get_version(frame), WL_MARSHAL_FLAG_DESTROY);
        return -2;
    }

    size_t tight_row = (size_t)st.w * 4u;
    size_t needed = tight_row * (size_t)st.h;
    if (needed > max_bytes) {
        if (out_w) *out_w = (int32_t)st.w;
        if (out_h) *out_h = (int32_t)st.h;
        W.proxy_marshal_flags(frame, 1, NULL, W.proxy_get_version(frame), WL_MARSHAL_FLAG_DESTROY);
        return -3;
    }

    if (ensure_shm_buffer(c, st.fmt, st.w, st.h, st.stride) < 0) {
        W.proxy_marshal_flags(frame, 1, NULL, W.proxy_get_version(frame), WL_MARSHAL_FLAG_DESTROY);
        return -1;
    }

    W.proxy_marshal_flags(frame, 0, NULL, W.proxy_get_version(frame), 0, c->wl_buf);
    int ok = pump_until(c->display, &st.done, 500);
    W.proxy_marshal_flags(frame, 1, NULL, W.proxy_get_version(frame), WL_MARSHAL_FLAG_DESTROY);
    if (ok < 0 || st.done != 1)
        return -1;

    int y_invert = (st.flags & 1u) != 0;
    for (uint32_t row = 0; row < st.h; row++) {
        uint32_t src_row = y_invert ? (st.h - 1u - row) : row;
        const uint8_t *src = c->shm_map + (size_t)src_row * (size_t)st.stride;
        uint8_t *dst = out_bgra + (size_t)row * tight_row;
        if (is_bgrx) {
            memcpy(dst, src, tight_row);
        } else {
            for (uint32_t px = 0; px < st.w; px++) {
                dst[px * 4 + 0] = src[px * 4 + 2];
                dst[px * 4 + 1] = src[px * 4 + 1];
                dst[px * 4 + 2] = src[px * 4 + 0];
                dst[px * 4 + 3] = 255;
            }
        }
    }

    if (out_w) *out_w = (int32_t)st.w;
    if (out_h) *out_h = (int32_t)st.h;
    return 0;
}
