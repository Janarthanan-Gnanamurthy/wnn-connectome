/* Stateful single-row inference engine for the highway-ResGRU family (K models, any H % 64 == 0).
 * One call per row: computes [x, dx, x-ema] stream features, runs K models, writes 2*K predictions.
 * Plain C99 + GCC vector extensions (lowered to AVX2/FMA, AVX or SSE depending on -m flags).
 * Deterministic: single thread, fixed summation order.
 * Build (Linux):   gcc -O3 -march=native -ffp-contract=off -shared -fPIC gru_engine.c -o libgru.so -lm
 * Build (Windows): gcc -O3 -march=native -ffp-contract=off -shared gru_engine.c -o gru.dll
 */
#include <math.h>
#include <string.h>
#include <stdlib.h>
#ifdef __FMA__
#include <immintrin.h>
#endif

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

typedef float v8 __attribute__((vector_size(32), aligned(32)));
typedef float v8u __attribute__((vector_size(32), aligned(4)));   /* unaligned load/store type */
typedef int v8i __attribute__((vector_size(32)));

#define NF 112
#define NS 336
#define TILE 64
#define MAXK 16
#define MAXH 512

static inline v8 vfma(v8 a, v8 b, v8 c) {
#ifdef __FMA__
    return (v8)_mm256_fmadd_ps((__m256)a, (__m256)b, (__m256)c);
#else
    return a * b + c;
#endif
}
static inline v8 vset1(float f) { v8 r = {f, f, f, f, f, f, f, f}; return r; }

/* Cephes-style expf, vectorised, |rel err| ~ 2e-7 on [-88, 88] */
static inline v8 vexp(v8 x) {
    const v8 hi = vset1(88.3762626647949f), lo = vset1(-88.3762626647949f);
    v8i mh = x > hi, ml = x < lo;   /* lane masks (-1 / 0) */
    x = (v8)(((v8i)hi & mh) | ((v8i)x & ~mh));
    x = (v8)(((v8i)lo & ml) | ((v8i)x & ~ml));
    v8 fx = x * vset1(1.44269504088896341f) + vset1(12582912.0f);
    fx = fx - vset1(12582912.0f);  /* round to nearest */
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
    n = (n + 127) << 23;
    return y * (v8)n;
}
static inline v8 vsigmoid(v8 x) { return vset1(1.0f) / (vset1(1.0f) + vexp(-x)); }
static inline v8 vtanh(v8 x) { return vset1(1.0f) - vset1(2.0f) / (vset1(1.0f) + vexp(x + x)); }

/* y[N] = b[N] + x[K] @ W[K,N]; W packed tile-major: [N/64][K][64]. N % 64 == 0.
 * With -DWF16 the matrices are IEEE fp16 (converted with F16C), halving weight bytes per row. */
#ifdef WF16
#include <immintrin.h>
static void matvec(const void *Wv, const float *restrict b, const float *restrict x, int K, int N, float *restrict y) {
    const unsigned short *Wp = (const unsigned short *)Wv;
    for (int t = 0; t < N / TILE; ++t) {
        const __m128i *w = (const __m128i *)(Wp + (size_t)t * K * TILE);
        const v8 *bb = (const v8 *)(b + t * TILE);
        v8 a0 = bb[0], a1 = bb[1], a2 = bb[2], a3 = bb[3], a4 = bb[4], a5 = bb[5], a6 = bb[6], a7 = bb[7];
        for (int i = 0; i < K; ++i, w += 8) {
            v8 xi = vset1(x[i]);
            a0 = vfma(xi, (v8)_mm256_cvtph_ps(_mm_load_si128(w + 0)), a0); a1 = vfma(xi, (v8)_mm256_cvtph_ps(_mm_load_si128(w + 1)), a1);
            a2 = vfma(xi, (v8)_mm256_cvtph_ps(_mm_load_si128(w + 2)), a2); a3 = vfma(xi, (v8)_mm256_cvtph_ps(_mm_load_si128(w + 3)), a3);
            a4 = vfma(xi, (v8)_mm256_cvtph_ps(_mm_load_si128(w + 4)), a4); a5 = vfma(xi, (v8)_mm256_cvtph_ps(_mm_load_si128(w + 5)), a5);
            a6 = vfma(xi, (v8)_mm256_cvtph_ps(_mm_load_si128(w + 6)), a6); a7 = vfma(xi, (v8)_mm256_cvtph_ps(_mm_load_si128(w + 7)), a7);
        }
        v8 *o = (v8 *)(y + t * TILE);
        o[0] = a0; o[1] = a1; o[2] = a2; o[3] = a3; o[4] = a4; o[5] = a5; o[6] = a6; o[7] = a7;
    }
}
#else
static void matvec(const void *Wv, const float *restrict b, const float *restrict x, int K, int N, float *restrict y) {
    const float *Wp = (const float *)Wv;
    for (int t = 0; t < N / TILE; ++t) {
        const v8 *w = (const v8 *)(Wp + (size_t)t * K * TILE);
        const v8 *bb = (const v8 *)(b + t * TILE);
        v8 a0 = bb[0], a1 = bb[1], a2 = bb[2], a3 = bb[3], a4 = bb[4], a5 = bb[5], a6 = bb[6], a7 = bb[7];
        for (int i = 0; i < K; ++i, w += 8) {
            v8 xi = vset1(x[i]);
            a0 = vfma(xi, w[0], a0); a1 = vfma(xi, w[1], a1); a2 = vfma(xi, w[2], a2); a3 = vfma(xi, w[3], a3);
            a4 = vfma(xi, w[4], a4); a5 = vfma(xi, w[5], a5); a6 = vfma(xi, w[6], a6); a7 = vfma(xi, w[7], a7);
        }
        v8 *o = (v8 *)(y + t * TILE);
        o[0] = a0; o[1] = a1; o[2] = a2; o[3] = a3; o[4] = a4; o[5] = a5; o[6] = a6; o[7] = a7;
    }
}
#endif

/* engine info: 1 = fp16 matrices */
EXPORT int eng_wf16(void) {
#ifdef WF16
    return 1;
#else
    return 0;
#endif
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

typedef struct {
    int H;
    const float *in_ln_w, *in_ln_b, *ip_W, *ip_b;
    const float *ln_w[2], *ln_b[2], *Wx[2], *bx[2], *Rh[2], *bh[2], *gW[2], *gb[2];
    const float *out_ln_w, *out_ln_b, *hd0_W, *hd0_b, *hd3_Wt, *hd3_b, *cal_a, *cal_b;
    float *h[2];
} Model;

typedef struct {
    int K;
    Model m[MAXK];
    float prev[NF], ema[NF];
    float *hstore;
    void *hraw;
} Engine;

/* scratch (static: engine is single-threaded) */
static float S_s[NS] __attribute__((aligned(32))), S_a[NS] __attribute__((aligned(32)));
static float S_u[MAXH] __attribute__((aligned(32))), S_v[MAXH] __attribute__((aligned(32)));
static float S_gx[3 * MAXH] __attribute__((aligned(32))), S_gh[3 * MAXH] __attribute__((aligned(32)));
static float S_cat[2 * MAXH] __attribute__((aligned(32))), S_g[MAXH] __attribute__((aligned(32)));
static float S_hd[64] __attribute__((aligned(32)));

/* blob layout per model is documented in cengine.py::pack_model; all offsets are 32-byte aligned */
EXPORT void *eng_create(const float *blob, const long long *offs, const int *Hs, int K) {
    if (K > MAXK) return NULL;
    Engine *e = (Engine *)calloc(1, sizeof(Engine));
    e->K = K;
    long long tot = 0;
    for (int k = 0; k < K; ++k) tot += 2 * Hs[k];
e->hraw = calloc((size_t)tot + 16, sizeof(float));        /* portable: manual 32-byte alignment */
    if (!e->hraw) { free(e); return NULL; }
    e->hstore = (float *)(((size_t)e->hraw + 31) & ~(size_t)31);
    memset(e->hstore, 0, sizeof(float) * tot);
    float *hp = e->hstore;
    const long long *o = offs;
    for (int k = 0; k < K; ++k) {
        Model *m = &e->m[k];
        m->H = Hs[k];
        if (m->H > MAXH || m->H % TILE) { free(e->hraw); free(e); return NULL; }
        m->in_ln_w = blob + *o++; m->in_ln_b = blob + *o++; m->ip_W = blob + *o++; m->ip_b = blob + *o++;
        for (int j = 0; j < 2; ++j) {
            m->ln_w[j] = blob + *o++; m->ln_b[j] = blob + *o++;
            m->Wx[j] = blob + *o++; m->bx[j] = blob + *o++;
            m->Rh[j] = blob + *o++; m->bh[j] = blob + *o++;
            m->gW[j] = blob + *o++; m->gb[j] = blob + *o++;
        }
        m->out_ln_w = blob + *o++; m->out_ln_b = blob + *o++;
        m->hd0_W = blob + *o++; m->hd0_b = blob + *o++; m->hd3_Wt = blob + *o++; m->hd3_b = blob + *o++;
        m->cal_a = blob + *o++; m->cal_b = blob + *o++;
        m->h[0] = hp; hp += m->H; m->h[1] = hp; hp += m->H;
    }
    return e;
}

static void model_step(Model *m, const float *s, float *pred) {
    const int H = m->H;
    layernorm(s, m->in_ln_w, m->in_ln_b, NS, S_a);
    matvec(m->ip_W, m->ip_b, S_a, NS, H, S_u);
    for (int j = 0; j < 2; ++j) {
        float *h = m->h[j];
        layernorm(S_u, m->ln_w[j], m->ln_b[j], H, S_v);
        matvec(m->Wx[j], m->bx[j], S_v, H, 3 * H, S_gx);
        matvec(m->Rh[j], m->bh[j], h, H, 3 * H, S_gh);
        for (int i = 0; i < H; i += 8) {           /* ONNX gate order z, r, h ; linear_before_reset=1 */
            v8 z = vsigmoid(*(v8 *)(S_gx + i) + *(v8 *)(S_gh + i));
            v8 r = vsigmoid(*(v8 *)(S_gx + H + i) + *(v8 *)(S_gh + H + i));
            v8 n = vtanh(*(v8 *)(S_gx + 2 * H + i) + r * *(v8 *)(S_gh + 2 * H + i));
            v8 hv = *(v8 *)(h + i);
            *(v8 *)(h + i) = n + z * (hv - n);
        }
        memcpy(S_cat, S_u, sizeof(float) * H);
        memcpy(S_cat + H, h, sizeof(float) * H);
        matvec(m->gW[j], m->gb[j], S_cat, 2 * H, H, S_g);
        for (int i = 0; i < H; i += 8) {
            v8 g = vsigmoid(*(v8 *)(S_g + i));
            v8 u = *(v8 *)(S_u + i);
            *(v8 *)(S_u + i) = u + g * (*(v8 *)(h + i) - u);
        }
    }
    layernorm(S_u, m->out_ln_w, m->out_ln_b, H, S_v);
    matvec(m->hd0_W, m->hd0_b, S_v, H, 64, S_hd);
    for (int i = 0; i < 64; ++i) { float a = S_hd[i]; S_hd[i] = 0.5f * a * (1.0f + erff(a * 0.70710678118654752f)); }
    for (int c = 0; c < 2; ++c) {
        float acc = 0.f;
        for (int i = 0; i < 64; ++i) acc += S_hd[i] * m->hd3_Wt[c * 64 + i];
        float d = acc + m->hd3_b[c];
        float p = d * m->cal_a[c] + m->cal_b[c];
        pred[c] = p < -2.f ? -2.f : (p > 2.f ? 2.f : p);
    }
}

static void features(Engine *e, const float *x, int reset) {
    if (reset) {
        memcpy(e->prev, x, sizeof(float) * NF);
        memcpy(e->ema, x, sizeof(float) * NF);
        for (int k = 0; k < e->K; ++k) {
            memset(e->m[k].h[0], 0, sizeof(float) * e->m[k].H);
            memset(e->m[k].h[1], 0, sizeof(float) * e->m[k].H);
        }
    }
    for (int i = 0; i < NF; ++i) {
        float xi = x[i];
        float t = xi - e->ema[i];
        float em = e->ema[i] + 0.1f * t;     /* same float32 ops as numpy: ema += 0.1*(x-ema) (no contraction: -ffp-contract=off) */
        e->ema[i] = em;
        S_s[i] = xi;
        S_s[NF + i] = xi - e->prev[i];
        S_s[2 * NF + i] = xi - em;
        e->prev[i] = xi;
    }
}

/* one row: out gets 2*K predictions; returns 0 */
EXPORT int eng_step(void *ev, const float *x, float *out, int reset) {
    Engine *e = (Engine *)ev;
    features(e, x, reset);
    for (int k = 0; k < e->K; ++k) model_step(&e->m[k], S_s, out + 2 * k);
    return 0;
}

/* T rows in one call (benchmark of pure compute; also usable for offline scoring) */
EXPORT int eng_run(void *ev, const float *X, int T, float *out, int reset_first) {
    Engine *e = (Engine *)ev;
    for (int t = 0; t < T; ++t) {
        features(e, X + (size_t)t * NF, reset_first && t == 0);
        for (int k = 0; k < e->K; ++k) model_step(&e->m[k], S_s, out + (size_t)t * 2 * e->K + 2 * k);
    }
    return 0;
}

EXPORT void eng_free(void *ev) {
    Engine *e = (Engine *)ev;
    if (!e) return;
    free(e->hraw);
    free(e);
}
