/* gru_engine.c (engine_rsem, API 6 = engine_lbf API 5 + the regime-switching event head) -- stateful single-row inference
 * engine for the ResGRU family with
 * STRUCTURALLY DIFFERENT ensemble members.
 *
 * Feature bank (computed ONCE per row, shared by all members):
 *   x[112] (non-finite values replaced by the previous row's value), dx = x - x_prev,
 *   and for every bank entry a: dev_a = x - ema_a with ema_0 = x_0, ema_t = ema_{t-1} + alpha_a*(x_t - ema_{t-1}).
 *   An entry is either float32 (legacy 'stream' arithmetic, bit-identical to solution.py / engine_pkg) or
 *   float64 (multiscale entries: the recurrence is run in double, dev = (float)((double)x - ema)).
 * Member input (per member):
 *   in_kind 0 (bank) : [x | dx | dev_idx0 | dev_idx1 | ...]   (stream = bank entry {0.1, f32}; multiscale = k f64 entries)
 *   in_kind 1 (raw)  : clamp((x - mean) / std, -c, c)         (raw_std, float32 ops exactly as torch)
 * Member network:
 *   [LN(in_dim)] -> Linear(in_dim->H) -> L blocks -> [LN(H)] -> Linear(H->Hd) -> GELU(erf) -> Linear(Hd->2)
 *   -> clamp(a*y+b, +-2)
 *   block 0 (highway): v = LN(u); h = GRU(v, h); g = sigmoid(Wg [u, h] + bg); u = u + g*(h - u)
 *   block 1 (plain)  : h = GRU(u, h); u = h
 * Lattice head (icfg C_HEADK = 1, next/lbf.py LatticeHead mode 'hold'), replaces the direct head:
 *   mk = |x[a6col] + 5.19934| < 1e-3 ; q = GELU(Wl0 [LN-out(H), mk] + bl0) (lmid) ; z = Wl3 q + bl3 (lout >= 2(S+2))
 *   per target c: e = z[c(S+2) .. +S), a = sigmoid(mk ? z[c(S+2)+S+1] : z[c(S+2)+S]) ; ell_c = a*ell_c + e (state)
 *   b = softmax(ell_c) ; f = sum b|v|v / (sum b|v| + 1e-6) with the state values v[S] ; pred = clamp(a_c f + b_c)
 * Regime head (icfg C_HEADK = 2, next/rsem.py RSEM), replaces the direct head:
 *   mk as above; age = 0 on a marker row else min(age + 1, 5000) (5000 after a reset); af = log1p(age) / log1p(5000)
 *   z = Wrg [o, mk] + brg ; e = 4 tanh(z[0:R] / 4) ; q = softmax(z[R:2R]) ; s = sigmoid(z[2R])
 *   alpha = ((1 - s) alpha + s q) * exp(e - max e), normalised (state; uniform after a reset)
 *   u = GELU(Wl0 [o, mk, af, alpha] + bl0) (lmid) ; u = u * (1 + alpha G) + alpha B ; z = Wl3 u + bl3 (lout >= 2S+2)
 *   per target c: b = softmax(z[cS .. cS+S)) ; f = sum b|v|v / (sum b|v| + 1e-6) ; d = z[2S + c]
 *   pred = clamp(a_c (k_c f + (1 - k_c) d) + b_c)       k = sigmoid(kappa) stored as kmix
 * Output: out[0..1] = sum_k wt_k * pred_k, then the K member predictions out[2+2k .. 3+2k].
 *
 * Portability: plain C99 + GCC/Clang vector extensions (AVX2/FMA, AVX, SSE2 or NEON depending on -m flags).
 * -ffp-contract=off is REQUIRED (bit-exact features; numpy computes the EMA unfused).
 * fp16 weights: -DWF16 (requires F16C). Single thread, fixed summation order, no -ffast-math.
 * Robustness: a member whose prediction is non-finite outputs 0 for that row and has its hidden state reset.
 */
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <stdint.h>
#if defined(__FMA__) || defined(__F16C__)
#include <immintrin.h>
#endif

#if defined(WF16) && !defined(__F16C__)
#error "WF16 build requires F16C (compile with -mf16c or -march=native on an F16C-capable CPU)"
#endif

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

#define ENGINE_API_VERSION 6
#define NF 112
#define TILE 64
#define MAXK 16
#define MAXH 512
#define MAXHD 256
#define MAXL 4
#define MAXA 8                         /* bank entries (package-wide) */
#define MAXIDX 8                       /* bank entries used by one member */
#define MAXIN (NF * (2 + MAXIDX))
#define ARRAYS_PER_MODEL (4 + 8 * MAXL + 10 + 5 + 5)
#define MAXR 16                        /* regimes */
#define AGE_CAP 5000.0f
#define MAXLS 128                      /* lattice states per target */
#define MAXLOUT 320
#define ICFG 24
#define FCFG 4

/* array slots (offset -1 = absent) */
enum { A_IN_LN_W = 0, A_IN_LN_B = 1, A_IP_W = 2, A_IP_B = 3, A_BLK = 4,      /* block j: A_BLK + 8*j + {0..7} */
       A_OUT_LN_W = 4 + 8 * MAXL, A_OUT_LN_B, A_HD0_W, A_HD0_B, A_HD3_WT, A_HD3_B, A_CAL_A, A_CAL_B, A_X_MEAN, A_X_STD,
       A_LH0_W, A_LH0_B, A_LH3_W, A_LH3_B, A_LV, A_RG_W, A_RG_B, A_FG, A_FB, A_KMIX };
enum { B_LN_W = 0, B_LN_B, B_WX, B_BX, B_RH, B_BH, B_GW, B_GB };
/* icfg slots */
enum { C_H = 0, C_HD, C_L, C_INKIND, C_INDIM, C_INNORM, C_OUTNORM, C_BLOCK, C_NIDX, C_IDX0 };
enum { C_HEADK = 17, C_LMID, C_LS, C_LOUT, C_A6, C_R };  /* head: 0 direct, 1 lattice, 2 regime (C_R = regimes) */
/* fcfg slots */
enum { F_WT = 0, F_CLAMP = 1 };

/* exported API (ctypes) */
EXPORT int eng_api_version(void);
EXPORT int eng_arrays_per_model(void);
EXPORT int eng_icfg_len(void);
EXPORT int eng_fcfg_len(void);
EXPORT int eng_wf16(void);
EXPORT int eng_isa(void);
EXPORT void *eng_create(const float *blob, const long long *offs, const int *icfg, const float *fcfg,
                        const double *alphas, const int *is64, int NA, int K);
EXPORT int eng_step(void *ev, const float *x, float *out, int reset);
EXPORT int eng_run(void *ev, const float *X, int T, float *out, int reset_first);
EXPORT void eng_free(void *ev);

typedef float v8 __attribute__((vector_size(32), aligned(32)));
typedef int32_t v8i __attribute__((vector_size(32), aligned(32)));

static inline v8 vfma(v8 a, v8 b, v8 c) {
#ifdef __FMA__
    return (v8)_mm256_fmadd_ps((__m256)a, (__m256)b, (__m256)c);
#else
    return a * b + c;
#endif
}
static inline v8 vset1(float f) { v8 r = {f, f, f, f, f, f, f, f}; return r; }

/* Cephes-style expf, vectorised, |rel err| ~ 2e-7; input clamped to [-87, 88] (2^n stays a finite normal). */
static inline v8 vexp(v8 x) {
    const v8 hi = vset1(88.0f), lo = vset1(-87.0f);
    v8i mh = x > hi, ml = x < lo;
    x = (v8)(((v8i)hi & mh) | ((v8i)x & ~mh));
    x = (v8)(((v8i)lo & ml) | ((v8i)x & ~ml));
    v8 fx = x * vset1(1.44269504088896341f) + vset1(12582912.0f);
    fx = fx - vset1(12582912.0f);
    x = x - fx * vset1(0.693359375f);
    x = x + fx * vset1(2.12194440e-4f);
    v8 z = x * x;
    v8 y = vset1(1.9875691500E-4f);
    y = y * x + vset1(1.3981999507E-3f);
    y = y * x + vset1(8.3334519073E-3f);
    y = y * x + vset1(4.1665795894E-2f);
    y = y * x + vset1(1.6666665459E-1f);
    y = y * x + vset1(5.0000001201E-1f);
    y = y * z + x + vset1(1.0f);
    v8i n = __builtin_convertvector(fx, v8i);
    n = (n + 127) * (1 << 23);
    return y * (v8)n;
}
static inline v8 vsigmoid(v8 x) { return vset1(1.0f) / (vset1(1.0f) + vexp(-x)); }
static inline v8 vtanh(v8 x) { return vset1(1.0f) - vset1(2.0f) / (vset1(1.0f) + vexp(x + x)); }

/* y[N] = b[N] + x @ W[K,N] with x given as nseg segments of seglen floats (K = nseg*seglen; segment s holds
 * rows s*seglen .. s*seglen+seglen-1). W packed tile-major: [N/64][K][64]. N % 64 == 0; W, b, y 32-byte aligned.
 * The summation order (row 0..K-1) is that of one contiguous x, so results are bit-identical.
 * With -DWF16 the matrices are IEEE fp16 (converted with F16C), halving weight bytes per row. */
#ifdef WF16
static void matvec_s(const void *Wv, const float *restrict b, const float *const *xs, int nseg, int seglen, int N,
                     float *restrict y) {
    const unsigned short *Wp = (const unsigned short *)Wv;
    const int K = nseg * seglen;
    for (int t = 0; t < N / TILE; ++t) {
        const __m128i *w = (const __m128i *)(Wp + (size_t)t * (size_t)K * TILE);
        const v8 *bb = (const v8 *)(b + t * TILE);
        v8 a0 = bb[0], a1 = bb[1], a2 = bb[2], a3 = bb[3], a4 = bb[4], a5 = bb[5], a6 = bb[6], a7 = bb[7];
        for (int sg = 0; sg < nseg; ++sg) {
            const float *x = xs[sg];
            for (int i = 0; i < seglen; ++i, w += 8) {
                v8 xi = vset1(x[i]);
                a0 = vfma(xi, (v8)_mm256_cvtph_ps(_mm_load_si128(w + 0)), a0); a1 = vfma(xi, (v8)_mm256_cvtph_ps(_mm_load_si128(w + 1)), a1);
                a2 = vfma(xi, (v8)_mm256_cvtph_ps(_mm_load_si128(w + 2)), a2); a3 = vfma(xi, (v8)_mm256_cvtph_ps(_mm_load_si128(w + 3)), a3);
                a4 = vfma(xi, (v8)_mm256_cvtph_ps(_mm_load_si128(w + 4)), a4); a5 = vfma(xi, (v8)_mm256_cvtph_ps(_mm_load_si128(w + 5)), a5);
                a6 = vfma(xi, (v8)_mm256_cvtph_ps(_mm_load_si128(w + 6)), a6); a7 = vfma(xi, (v8)_mm256_cvtph_ps(_mm_load_si128(w + 7)), a7);
            }
        }
        v8 *o = (v8 *)(y + t * TILE);
        o[0] = a0; o[1] = a1; o[2] = a2; o[3] = a3; o[4] = a4; o[5] = a5; o[6] = a6; o[7] = a7;
    }
}
#else
static void matvec_s(const void *Wv, const float *restrict b, const float *const *xs, int nseg, int seglen, int N,
                     float *restrict y) {
    const float *Wp = (const float *)Wv;
    const int K = nseg * seglen;
    for (int t = 0; t < N / TILE; ++t) {
        const v8 *w = (const v8 *)(Wp + (size_t)t * (size_t)K * TILE);
        const v8 *bb = (const v8 *)(b + t * TILE);
        v8 a0 = bb[0], a1 = bb[1], a2 = bb[2], a3 = bb[3], a4 = bb[4], a5 = bb[5], a6 = bb[6], a7 = bb[7];
        for (int sg = 0; sg < nseg; ++sg) {
            const float *x = xs[sg];
            for (int i = 0; i < seglen; ++i, w += 8) {
                v8 xi = vset1(x[i]);
                a0 = vfma(xi, w[0], a0); a1 = vfma(xi, w[1], a1); a2 = vfma(xi, w[2], a2); a3 = vfma(xi, w[3], a3);
                a4 = vfma(xi, w[4], a4); a5 = vfma(xi, w[5], a5); a6 = vfma(xi, w[6], a6); a7 = vfma(xi, w[7], a7);
            }
        }
        v8 *o = (v8 *)(y + t * TILE);
        o[0] = a0; o[1] = a1; o[2] = a2; o[3] = a3; o[4] = a4; o[5] = a5; o[6] = a6; o[7] = a7;
    }
}
#endif
static void matvec(const void *W, const float *restrict b, const float *x, int K, int N, float *restrict y) {
    const float *xs[1];
    xs[0] = x;
    matvec_s(W, b, xs, 1, K, N, y);
}

EXPORT int eng_api_version(void) { return ENGINE_API_VERSION; }
EXPORT int eng_arrays_per_model(void) { return ARRAYS_PER_MODEL; }
EXPORT int eng_icfg_len(void) { return ICFG; }
EXPORT int eng_fcfg_len(void) { return FCFG; }
EXPORT int eng_wf16(void) {
#ifdef WF16
    return 1;
#else
    return 0;
#endif
}
/* bit 0: FMA used, bit 1: F16C, bit 2: AVX, bit 3: AVX2, bit 4: AVX-512F (compile-time) */
EXPORT int eng_isa(void) {
    int r = 0;
#ifdef __FMA__
    r |= 1;
#endif
#ifdef __F16C__
    r |= 2;
#endif
#ifdef __AVX__
    r |= 4;
#endif
#ifdef __AVX2__
    r |= 8;
#endif
#ifdef __AVX512F__
    r |= 16;
#endif
    return r;
}

static void layernorm(const float *x, const float *w, const float *b, int n, float *y) {
    float mu = 0.f, var = 0.f;
    for (int i = 0; i < n; ++i) mu += x[i];
    mu /= (float)n;
    for (int i = 0; i < n; ++i) { float d = x[i] - mu; var += d * d; }
    var /= (float)n;
    float inv = 1.0f / sqrtf(var + 1e-5f);
    for (int i = 0; i < n; ++i) y[i] = (x[i] - mu) * inv * w[i] + b[i];
}

/* layernorm over nseg segments of NF floats (same summation order as one contiguous vector) -> y contiguous */
static void layernorm_s(const float *const *xs, int nseg, const float *w, const float *b, float *y) {
    const int n = nseg * NF;
    float mu = 0.f, var = 0.f;
    for (int sg = 0; sg < nseg; ++sg) for (int i = 0; i < NF; ++i) mu += xs[sg][i];
    mu /= (float)n;
    for (int sg = 0; sg < nseg; ++sg) for (int i = 0; i < NF; ++i) { float d = xs[sg][i] - mu; var += d * d; }
    var /= (float)n;
    float inv = 1.0f / sqrtf(var + 1e-5f);
    for (int sg = 0; sg < nseg; ++sg)
        for (int i = 0; i < NF; ++i) { int j = sg * NF + i; y[j] = (xs[sg][i] - mu) * inv * w[j] + b[j]; }
}

typedef struct {
    int H, Hd, L, in_kind, in_dim, in_norm, out_norm, block, nidx, idx[MAXIDX];
    float wt, clampv;
    const float *in_ln_w, *in_ln_b, *ip_W, *ip_b;
    const float *ln_w[MAXL], *ln_b[MAXL], *Wx[MAXL], *bx[MAXL], *Rh[MAXL], *bh[MAXL], *gW[MAXL], *gb[MAXL];
    const float *out_ln_w, *out_ln_b, *hd0_W, *hd0_b, *hd3_Wt, *hd3_b, *cal_a, *cal_b, *x_mean, *x_std;
    int headk, lmid, ls, lout, a6col, R;
    const float *lh0_W, *lh0_b, *lh3_W, *lh3_b, *lv, *rg_W, *rg_b, *fg, *fb, *kmix;
    float *alpha;                      /* regime head state: R beliefs, then the age counter */
    float *h[MAXL];
    float *ell;                        /* lattice state, 2 x ls */
} Model;

typedef struct {
    int K, NA;
    int is64[MAXA];
    double alpha64[MAXA];
    float alpha32[MAXA];
    Model m[MAXK];
    float prev[NF];
    float ema32[MAXA][NF];
    double ema64[MAXA][NF];
    float *hstore;
    void *hraw;
} Engine;

/* scratch (static: the engine is single-threaded; one library instance per process).
 * S_bank = [x | dx | dev_0 | dev_1 | ...]: every bank member reads its input segments in place (no copy). */
static float S_bank[NF * (2 + MAXA)] __attribute__((aligned(32)));
#define S_x (S_bank)
#define S_dx (S_bank + NF)
#define S_DEV(a) (S_bank + (size_t)(2 + (a)) * NF)
static float S_in[MAXIN] __attribute__((aligned(32))), S_a[MAXIN] __attribute__((aligned(32)));
static float S_u[MAXH] __attribute__((aligned(32))), S_v[MAXH] __attribute__((aligned(32)));
static float S_gx[3 * MAXH] __attribute__((aligned(32))), S_gh[3 * MAXH] __attribute__((aligned(32)));
static float S_cat[2 * MAXH] __attribute__((aligned(32))), S_g[MAXH] __attribute__((aligned(32)));
static float S_hd[MAXHD] __attribute__((aligned(32)));

static int aligned32(const void *p) { return ((uintptr_t)p & 31u) == 0; }

/* blob: one float32 buffer holding all arrays (fp16 matrices occupy half as many float32 slots);
 * offs[ARRAYS_PER_MODEL*K]: float32 offsets (multiple of 8 -> 32-byte aligned) or -1 for an absent array;
 * icfg[ICFG*K], fcfg[FCFG*K]: member configuration (see enums); alphas[NA], is64[NA]: bank entries.
 * Returns NULL on any validation error. */
EXPORT void *eng_create(const float *blob, const long long *offs, const int *icfg, const float *fcfg,
                        const double *alphas, const int *is64, int NA, int K) {
    if (!blob || !offs || !icfg || !fcfg || K < 1 || K > MAXK || NA < 0 || NA > MAXA || !aligned32(blob)) return NULL;
    if (NA > 0 && (!alphas || !is64)) return NULL;
    for (int a = 0; a < NA; ++a) {
        if (!(alphas[a] > 0.0 && alphas[a] <= 1.0)) return NULL;
        if (is64[a] != 0 && is64[a] != 1) return NULL;
    }
    long long tot = 0;
    for (int k = 0; k < K; ++k) {
        const int *c = icfg + (size_t)k * ICFG;
        const long long *o = offs + (size_t)k * ARRAYS_PER_MODEL;
        int H = c[C_H], Hd = c[C_HD], L = c[C_L];
        if (H < TILE || H > MAXH || H % TILE) return NULL;
        if (Hd < TILE || Hd > MAXHD || Hd % TILE) return NULL;
        if (L < 1 || L > MAXL) return NULL;
        if ((c[C_INNORM] | c[C_OUTNORM] | c[C_BLOCK]) & ~1) return NULL;
        if (c[C_INKIND] == 0) {
            if (c[C_NIDX] < 0 || c[C_NIDX] > MAXIDX || c[C_INDIM] != NF * (2 + c[C_NIDX])) return NULL;
            for (int j = 0; j < c[C_NIDX]; ++j)
                if (c[C_IDX0 + j] < 0 || c[C_IDX0 + j] >= NA) return NULL;
        } else if (c[C_INKIND] == 1) {
            if (c[C_INDIM] != NF || o[A_X_MEAN] < 0 || o[A_X_STD] < 0) return NULL;
            if (!(fcfg[(size_t)k * FCFG + F_CLAMP] > 0.f)) return NULL;
        } else {
            return NULL;
        }
        for (int i = 0; i < ARRAYS_PER_MODEL; ++i)
            if (o[i] < -1 || (o[i] >= 0 && (o[i] & 7))) return NULL;
        const int need[] = {A_IP_W, A_IP_B, A_HD0_W, A_HD0_B, A_HD3_WT, A_HD3_B, A_CAL_A, A_CAL_B};
        for (size_t i = 0; i < sizeof(need) / sizeof(need[0]); ++i)
            if (o[need[i]] < 0) return NULL;
        if (c[C_INNORM] && (o[A_IN_LN_W] < 0 || o[A_IN_LN_B] < 0)) return NULL;
        if (c[C_OUTNORM] && (o[A_OUT_LN_W] < 0 || o[A_OUT_LN_B] < 0)) return NULL;
        for (int j = 0; j < L; ++j) {
            const long long *bo = o + A_BLK + 8 * j;
            if (bo[B_WX] < 0 || bo[B_BX] < 0 || bo[B_RH] < 0 || bo[B_BH] < 0) return NULL;
            if (c[C_BLOCK] == 0 && (bo[B_LN_W] < 0 || bo[B_LN_B] < 0 || bo[B_GW] < 0 || bo[B_GB] < 0)) return NULL;
        }
        if (c[C_HEADK] == 1) {
            if (c[C_LMID] < TILE || c[C_LMID] > MAXHD || c[C_LMID] % TILE) return NULL;
            if (c[C_LS] < 1 || c[C_LS] > MAXLS) return NULL;
            if (c[C_LOUT] % TILE || c[C_LOUT] < 2 * (c[C_LS] + 2) || c[C_LOUT] > MAXLOUT) return NULL;
            if (c[C_A6] < 0 || c[C_A6] >= NF || H + 1 > 2 * MAXH) return NULL;
            if (o[A_LH0_W] < 0 || o[A_LH0_B] < 0 || o[A_LH3_W] < 0 || o[A_LH3_B] < 0 || o[A_LV] < 0) return NULL;
            tot += (long long)((2 * c[C_LS] + 7) / 8 * 8);
        } else if (c[C_HEADK] == 2) {
            if (c[C_LMID] < TILE || c[C_LMID] > MAXHD || c[C_LMID] % TILE) return NULL;
            if (c[C_LS] < 1 || c[C_LS] > MAXLS || c[C_R] < 1 || c[C_R] > MAXR) return NULL;
            if (c[C_LOUT] % TILE || c[C_LOUT] < 2 * c[C_LS] + 2 || c[C_LOUT] > MAXLOUT) return NULL;
            if (c[C_A6] < 0 || c[C_A6] >= NF || H + 2 + c[C_R] > 2 * MAXH || 2 * c[C_R] + 1 > TILE) return NULL;
            if (o[A_LH0_W] < 0 || o[A_LH0_B] < 0 || o[A_LH3_W] < 0 || o[A_LH3_B] < 0 || o[A_LV] < 0) return NULL;
            if (o[A_RG_W] < 0 || o[A_RG_B] < 0 || o[A_FG] < 0 || o[A_FB] < 0 || o[A_KMIX] < 0) return NULL;
            tot += (long long)((c[C_R] + 1 + 7) / 8 * 8);
        } else if (c[C_HEADK] != 0) {
            return NULL;
        }
        tot += (long long)L * (long long)H;
    }
    Engine *e = (Engine *)calloc(1, sizeof(Engine));
    if (!e) return NULL;
    e->K = K; e->NA = NA;
    for (int a = 0; a < NA; ++a) { e->is64[a] = is64[a]; e->alpha64[a] = alphas[a]; e->alpha32[a] = (float)alphas[a]; }
    e->hraw = calloc((size_t)tot + 8, sizeof(float));          /* manual 32-byte alignment (portable) */
    if (!e->hraw) { free(e); return NULL; }
    e->hstore = (float *)(((uintptr_t)e->hraw + 31) & ~(uintptr_t)31);
    float *hp = e->hstore;
#define P(i) (o[i] < 0 ? (const float *)0 : blob + o[i])
    for (int k = 0; k < K; ++k) {
        const int *c = icfg + (size_t)k * ICFG;
        const long long *o = offs + (size_t)k * ARRAYS_PER_MODEL;
        Model *m = &e->m[k];
        m->H = c[C_H]; m->Hd = c[C_HD]; m->L = c[C_L]; m->in_kind = c[C_INKIND]; m->in_dim = c[C_INDIM];
        m->in_norm = c[C_INNORM]; m->out_norm = c[C_OUTNORM]; m->block = c[C_BLOCK];
        m->nidx = m->in_kind == 0 ? c[C_NIDX] : 0;
        for (int j = 0; j < m->nidx; ++j) m->idx[j] = c[C_IDX0 + j];
        m->wt = fcfg[(size_t)k * FCFG + F_WT]; m->clampv = fcfg[(size_t)k * FCFG + F_CLAMP];
        m->in_ln_w = P(A_IN_LN_W); m->in_ln_b = P(A_IN_LN_B); m->ip_W = P(A_IP_W); m->ip_b = P(A_IP_B);
        for (int j = 0; j < m->L; ++j) {
            const int b0 = A_BLK + 8 * j;
            m->ln_w[j] = P(b0 + B_LN_W); m->ln_b[j] = P(b0 + B_LN_B); m->Wx[j] = P(b0 + B_WX); m->bx[j] = P(b0 + B_BX);
            m->Rh[j] = P(b0 + B_RH); m->bh[j] = P(b0 + B_BH); m->gW[j] = P(b0 + B_GW); m->gb[j] = P(b0 + B_GB);
            m->h[j] = hp; hp += m->H;
        }
        m->out_ln_w = P(A_OUT_LN_W); m->out_ln_b = P(A_OUT_LN_B); m->hd0_W = P(A_HD0_W); m->hd0_b = P(A_HD0_B);
        m->hd3_Wt = P(A_HD3_WT); m->hd3_b = P(A_HD3_B); m->cal_a = P(A_CAL_A); m->cal_b = P(A_CAL_B);
        m->x_mean = P(A_X_MEAN); m->x_std = P(A_X_STD);
        m->headk = c[C_HEADK]; m->lmid = c[C_LMID]; m->ls = c[C_LS]; m->lout = c[C_LOUT]; m->a6col = c[C_A6];
        m->lh0_W = P(A_LH0_W); m->lh0_b = P(A_LH0_B); m->lh3_W = P(A_LH3_W); m->lh3_b = P(A_LH3_B); m->lv = P(A_LV);
        m->R = c[C_R]; m->rg_W = P(A_RG_W); m->rg_b = P(A_RG_B); m->fg = P(A_FG); m->fb = P(A_FB); m->kmix = P(A_KMIX);
        m->ell = 0; m->alpha = 0;
        if (m->headk == 1) { m->ell = hp; hp += (2 * m->ls + 7) / 8 * 8; }
        if (m->headk == 2) { m->alpha = hp; hp += (m->R + 1 + 7) / 8 * 8; }
    }
#undef P
    return e;
}

static void model_reset(Model *m) {
    for (int j = 0; j < m->L; ++j) memset(m->h[j], 0, sizeof(float) * (size_t)m->H);
    if (m->ell) memset(m->ell, 0, sizeof(float) * (size_t)(2 * m->ls));
    if (m->alpha) {
        for (int r = 0; r < m->R; ++r) m->alpha[r] = 1.0f / (float)m->R;
        m->alpha[m->R] = AGE_CAP;
    }
}

/* member input as segments of NF floats (bank members read the shared bank in place; raw_std writes S_in) */
static int member_segs(const Model *m, const float **xs) {
    if (m->in_kind == 1) {
        const float c = m->clampv, nc = -m->clampv;
        for (int i = 0; i < NF; ++i) {
            float z = (S_x[i] - m->x_mean[i]) / m->x_std[i];     /* torch: clamp((x - mean) / std, -c, c) */
            S_in[i] = z > c ? c : (z < nc ? nc : z);
        }
        xs[0] = S_in;
        return 1;
    }
    xs[0] = S_x;
    xs[1] = S_dx;
    for (int j = 0; j < m->nidx; ++j) xs[2 + j] = S_DEV(m->idx[j]);
    return 2 + m->nidx;
}

static void model_step(Model *m, float *pred) {
    const int H = m->H, Hd = m->Hd;
    const float *xs[2 + MAXIDX];
    const int ns = member_segs(m, xs);
    if (m->in_norm) {
        layernorm_s(xs, ns, m->in_ln_w, m->in_ln_b, S_a);
        matvec(m->ip_W, m->ip_b, S_a, m->in_dim, H, S_u);
    } else {
        matvec_s(m->ip_W, m->ip_b, xs, ns, NF, H, S_u);
    }
    for (int j = 0; j < m->L; ++j) {
        float *h = m->h[j];
        const float *src = S_u;
        if (m->block == 0) { layernorm(S_u, m->ln_w[j], m->ln_b[j], H, S_v); src = S_v; }
        matvec(m->Wx[j], m->bx[j], src, H, 3 * H, S_gx);
        matvec(m->Rh[j], m->bh[j], h, H, 3 * H, S_gh);
        for (int i = 0; i < H; i += 8) {           /* ONNX gate order z, r, h ; linear_before_reset=1 */
            v8 z = vsigmoid(*(v8 *)(S_gx + i) + *(v8 *)(S_gh + i));
            v8 r = vsigmoid(*(v8 *)(S_gx + H + i) + *(v8 *)(S_gh + H + i));
            v8 n = vtanh(*(v8 *)(S_gx + 2 * H + i) + r * *(v8 *)(S_gh + 2 * H + i));
            v8 hv = *(v8 *)(h + i);
            *(v8 *)(h + i) = n + z * (hv - n);
        }
        if (m->block == 0) {
            memcpy(S_cat, S_u, sizeof(float) * (size_t)H);
            memcpy(S_cat + H, h, sizeof(float) * (size_t)H);
            matvec(m->gW[j], m->gb[j], S_cat, 2 * H, H, S_g);
            for (int i = 0; i < H; i += 8) {
                v8 g = vsigmoid(*(v8 *)(S_g + i));
                v8 u = *(v8 *)(S_u + i);
                *(v8 *)(S_u + i) = u + g * (*(v8 *)(h + i) - u);
            }
        } else {
            memcpy(S_u, h, sizeof(float) * (size_t)H);
        }
    }
    const float *o = S_u;
    if (m->out_norm) { layernorm(S_u, m->out_ln_w, m->out_ln_b, H, S_v); o = S_v; }
    if (m->headk == 1) {
        const int LS = m->ls, LM = m->lmid, LO = m->lout;
        const float mk = fabsf(S_x[m->a6col] - (-5.19934f)) < 1e-3f ? 1.0f : 0.0f;
        memcpy(S_cat, o, sizeof(float) * (size_t)H);
        S_cat[H] = mk;
        matvec(m->lh0_W, m->lh0_b, S_cat, H + 1, LM, S_hd);
        for (int i = 0; i < LM; ++i) { float q = S_hd[i]; S_hd[i] = 0.5f * q * (1.0f + erff(q * 0.70710678118654752f)); }
        matvec(m->lh3_W, m->lh3_b, S_hd, LM, LO, S_gx);
        int lbad = 0;
        for (int c = 0; c < 2; ++c) {
            const float *z = S_gx + (size_t)c * (size_t)(LS + 2);
            float *ell = m->ell + (size_t)c * (size_t)LS;
            const float zz = mk > 0.5f ? z[LS + 1] : z[LS];
            const float a = 1.0f / (1.0f + expf(-zz));
            float mx = -INFINITY;
            for (int s = 0; s < LS; ++s) { float v = a * ell[s] + z[s]; ell[s] = v; if (v > mx) mx = v; }
            double Z = 0.0, num = 0.0, den = 0.0;
            for (int s = 0; s < LS; ++s) {
                const double b = (double)expf(ell[s] - mx), v = (double)m->lv[s], av = fabs(v);
                Z += b; num += b * av * v; den += b * av;
            }
            const float f = (float)((num / Z) / (den / Z + 1e-6));
            const float p = f * m->cal_a[c] + m->cal_b[c];
            if (p >= -2.f && p <= 2.f) pred[c] = p;
            else if (p > 2.f) pred[c] = 2.f;
            else if (p < -2.f) pred[c] = -2.f;
            else { pred[c] = 0.f; lbad = 1; }
        }
        if (lbad) model_reset(m);
        return;
    }
    if (m->headk == 2) {
        const int LS = m->ls, LM = m->lmid, LO = m->lout, R = m->R;
        const float mk = fabsf(S_x[m->a6col] - (-5.19934f)) < 1e-3f ? 1.0f : 0.0f;
        float *al = m->alpha;
        float age = mk > 0.5f ? 0.0f : fminf(al[R] + 1.0f, AGE_CAP);
        al[R] = age;
        memcpy(S_cat, o, sizeof(float) * (size_t)H);
        S_cat[H] = mk;
        matvec(m->rg_W, m->rg_b, S_cat, H + 1, TILE, S_g);              /* 2R+1 used of TILE outputs */
        float e[MAXR], q[MAXR], emx = -INFINITY, qmx = -INFINITY, qs = 0.0f, tot = 0.0f;
        for (int r = 0; r < R; ++r) {
            e[r] = 4.0f * tanhf(S_g[r] / 4.0f); if (e[r] > emx) emx = e[r];
            if (S_g[R + r] > qmx) qmx = S_g[R + r];
        }
        for (int r = 0; r < R; ++r) { q[r] = expf(S_g[R + r] - qmx); qs += q[r]; }
        const float sw = 1.0f / (1.0f + expf(-S_g[2 * R]));
        for (int r = 0; r < R; ++r) {
            float a = ((1.0f - sw) * al[r] + sw * (q[r] / qs)) * expf(e[r] - emx);
            al[r] = a; tot += a;
        }
        int rbad = !(tot > 0.0f) || !isfinite(tot);
        for (int r = 0; r < R; ++r) al[r] = rbad ? 1.0f / (float)R : al[r] / tot;
        S_cat[H + 1] = log1pf(age) / log1pf(AGE_CAP);
        for (int r = 0; r < R; ++r) S_cat[H + 2 + r] = al[r];
        matvec(m->lh0_W, m->lh0_b, S_cat, H + 2 + R, LM, S_hd);
        for (int i = 0; i < LM; ++i) {
            float v = S_hd[i];
            v = 0.5f * v * (1.0f + erff(v * 0.70710678118654752f));
            float g = 0.0f, bb = 0.0f;
            for (int r = 0; r < R; ++r) { g += al[r] * m->fg[(size_t)r * LM + i]; bb += al[r] * m->fb[(size_t)r * LM + i]; }
            S_hd[i] = v * (1.0f + g) + bb;
        }
        matvec(m->lh3_W, m->lh3_b, S_hd, LM, LO, S_gx);
        int bad2 = rbad;
        for (int c = 0; c < 2; ++c) {
            const float *z = S_gx + (size_t)c * (size_t)LS;
            float mx = -INFINITY;
            for (int s = 0; s < LS; ++s) if (z[s] > mx) mx = z[s];
            double Z = 0.0, num = 0.0, den = 0.0;
            for (int s = 0; s < LS; ++s) {
                const double b = (double)expf(z[s] - mx), v = (double)m->lv[s], av = fabs(v);
                Z += b; num += b * av * v; den += b * av;
            }
            const float f = (float)((num / Z) / (den / Z + 1e-6));
            const float pm = m->kmix[c] * f + (1.0f - m->kmix[c]) * S_gx[2 * LS + c];
            const float p = pm * m->cal_a[c] + m->cal_b[c];
            if (p >= -2.f && p <= 2.f) pred[c] = p;
            else if (p > 2.f) pred[c] = 2.f;
            else if (p < -2.f) pred[c] = -2.f;
            else { pred[c] = 0.f; bad2 = 1; }
        }
        if (bad2) model_reset(m);
        return;
    }
    matvec(m->hd0_W, m->hd0_b, o, H, Hd, S_hd);
    for (int i = 0; i < Hd; ++i) { float q = S_hd[i]; S_hd[i] = 0.5f * q * (1.0f + erff(q * 0.70710678118654752f)); }
    int bad = 0;
    for (int c = 0; c < 2; ++c) {
        float acc = 0.f;
        const float *wr = m->hd3_Wt + (size_t)c * (size_t)Hd;
        for (int i = 0; i < Hd; ++i) acc += S_hd[i] * wr[i];
        float p = (acc + m->hd3_b[c]) * m->cal_a[c] + m->cal_b[c];
        if (p >= -2.f && p <= 2.f) pred[c] = p;
        else if (p > 2.f) pred[c] = 2.f;
        else if (p < -2.f) pred[c] = -2.f;
        else { pred[c] = 0.f; bad = 1; }          /* NaN */
    }
    if (bad) model_reset(m);
}

static void features(Engine *e, const float *x, int reset) {
    if (reset) {
        for (int i = 0; i < NF; ++i) {
            float xi = isfinite(x[i]) ? x[i] : 0.f;
            e->prev[i] = xi;
            for (int a = 0; a < e->NA; ++a) { e->ema32[a][i] = xi; e->ema64[a][i] = (double)xi; }
        }
        for (int k = 0; k < e->K; ++k) model_reset(&e->m[k]);
    }
    for (int i = 0; i < NF; ++i) {
        float xi = x[i];
        if (!isfinite(xi)) xi = e->prev[i];
        S_x[i] = xi;
        S_dx[i] = xi - e->prev[i];
        e->prev[i] = xi;
    }
    for (int a = 0; a < e->NA; ++a) {
        if (e->is64[a]) {
            const double al = e->alpha64[a];
            double *em = e->ema64[a];
            float *dv = S_DEV(a);
            for (int i = 0; i < NF; ++i) {
                double xd = (double)S_x[i];
                double v = em[i] + al * (xd - em[i]);       /* unfused (-ffp-contract=off), as numpy float64 */
                em[i] = v;
                dv[i] = (float)(xd - v);
            }
        } else {
            const float al = e->alpha32[a];
            float *em = e->ema32[a];
            float *dv = S_DEV(a);
            for (int i = 0; i < NF; ++i) {
                float t = S_x[i] - em[i];
                float v = em[i] + al * t;                   /* same float32 ops as numpy: ema += a*(x-ema) */
                em[i] = v;
                dv[i] = S_x[i] - v;
            }
        }
    }
}

static void all_members(Engine *e, float *out) {
    float a0 = 0.f, a1 = 0.f;
    for (int k = 0; k < e->K; ++k) {
        float *pk = out + 2 + 2 * k;
        model_step(&e->m[k], pk);
        a0 += e->m[k].wt * pk[0];
        a1 += e->m[k].wt * pk[1];
    }
    out[0] = a0; out[1] = a1;
}

/* one row: out gets 2 + 2*K floats (weighted prediction, then members); returns 0 (or -1 on NULL engine) */
EXPORT int eng_step(void *ev, const float *x, float *out, int reset) {
    Engine *e = (Engine *)ev;
    if (!e || !x || !out) return -1;
    features(e, x, reset);
    all_members(e, out);
    return 0;
}

/* T rows in one call (offline scoring / pure-compute benchmark). out: T x (2 + 2K) */
EXPORT int eng_run(void *ev, const float *X, int T, float *out, int reset_first) {
    Engine *e = (Engine *)ev;
    if (!e || !X || !out || T < 0) return -1;
    const size_t stride = 2 + 2 * (size_t)e->K;
    for (int t = 0; t < T; ++t) {
        features(e, X + (size_t)t * (size_t)NF, reset_first && t == 0);
        all_members(e, out + (size_t)t * stride);
    }
    return 0;
}

EXPORT void eng_free(void *ev) {
    Engine *e = (Engine *)ev;
    if (!e) return;
    free(e->hraw);
    free(e);
}
