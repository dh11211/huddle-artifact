/* Redirects the app's open("/timing.lock") to $TLOCK; no root on this host. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
static const char *fix(const char *p) { const char *t = getenv("TLOCK"); return (t && p && !strcmp(p, "/timing.lock")) ? t : p; }
int open(const char *p, int f, ...) { static int (*o)(const char *, int, ...); if (!o) o = dlsym(RTLD_NEXT, "open");
  mode_t m = 0; if (f & O_CREAT) { va_list a; va_start(a, f); m = va_arg(a, int); va_end(a); } return o(fix(p), f, m); }
int open64(const char *p, int f, ...) { static int (*o)(const char *, int, ...); if (!o) o = dlsym(RTLD_NEXT, "open64");
  mode_t m = 0; if (f & O_CREAT) { va_list a; va_start(a, f); m = va_arg(a, int); va_end(a); } return o(fix(p), f, m); }
