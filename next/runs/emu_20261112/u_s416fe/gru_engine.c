#define I8_FORCE_EMU 1
#define VEC_PRELUDE 1
/* gru_engine.c (engine2, API 4) -- stateful single-row inference engine for the ResGRU family with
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
 *   block 2 (resscale, 2026-11-08): v = LN(u); h = GRU(v, h); u = u + s*h      (s: per-unit scale, in the B_GB slot)
 *   block 3 (lrgate,   2026-11-08): v = LN(u); h = GRU(v, h); g = sigmoid(Wu (Wd [u, h]) + bg); u = u + g*(h - u)
 *            (rank r = icfg[C_RANK], multiple of 64; the B_GW slot holds Wd [2H,r] packed, then Wu [r,H] packed)
 * Two-speed members ('Hold & Strike', API 5, 2026-11-09): icfg[C_SH] = S > 0 adds a slow lane of icfg[C_SL]
 *   highway blocks of width S that is stepped ONLY on marker rows (|x[icfg[C_MKCOL]] - fcfg[F_MKV]| < fcfg[F_MKT],
 *   float32, on the cleaned row x): su = Linear([o | a]) (o = the fast lane's output after out_norm, a = the
 *   in_norm'd member input), then the highway blocks, then slast = LN(su). On every row the head reads [o | slast]
 *   (hd0_W is [H+S, Hd]). slast and the slow GRU states persist between rows and reset with the sequence.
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
#if defined(__FMA__) || defined(__F16C__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#ifdef PROF
#include <x86intrin.h>
static unsigned long long T_sec[8];
#define PB(v) unsigned long long v = __rdtsc();
#define PE(v, i) T_sec[i] += __rdtsc() - v;
#else
#define PB(v)
#define PE(v, i)
#endif

#ifdef LRINT_GLIBC   /* emulate glibc's out-of-line lrintf (cvtss2si + ret) instead of the UCRT import */
static long __attribute__((noinline)) lrintf_like(float x) { return (long)_mm_cvtss_si32(_mm_set_ss(x)); }
#define lrintf(x) lrintf_like(x)
#endif

#if defined(WF16) && !defined(__F16C__)
#error "WF16 build requires F16C (compile with -mf16c or -march=native on an F16C-capable CPU)"
#endif
/* engine3: -DWI8 = int8 matrices (2026-11-07; the platform is 1 vCPU and the per-row cost is weight-memory traffic).
 * Each matrix W[K,N] is stored as int8 q[N/64][K/2][64][2] (pairs of consecutive input rows interleaved per output column)
 * followed by N float32 column scales s (W ~= q * s). Per call the input x is quantised to int16 with one scale
 * (|xq| <= 8191, round to nearest even), vpmaddwd multiplies int16 pairs into exact int32 sums, and
 * y = b + (s * xmax/8191) * sum: half the weight bytes of fp16, exact integer accumulation (deterministic).
 * Overflow bound: 2 * 8191 * 127 * (K/2) < 2^31 for K <= 2048. Requires AVX2; K (input size) must be even. */
#if defined(WI8) && defined(WF16)
#error "WI8 and WF16 are exclusive"
#endif
#if defined(WI8) && !defined(__AVX2__)
#error "WI8 build requires AVX2"
#endif

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

#define ENGINE_API_VERSION 5
#define NF 112
#define TILE 64
#define MAXK 16
#define MAXH 512
#define MAXHD 256
#define MAXL 4
#define MAXA 8                         /* bank entries (package-wide) */
#define MAXIDX 8                       /* bank entries used by one member */
#define MAXIN (NF * (2 + MAXIDX))
#define ARRAYS_PER_MODEL (4 + 8 * MAXL + 10 + 4 + 8 * MAXL)
#define ICFG 24
#define FCFG 4

/* array slots (offset -1 = absent) */
enum { A_IN_LN_W = 0, A_IN_LN_B = 1, A_IP_W = 2, A_IP_B = 3, A_BLK = 4,      /* block j: A_BLK + 8*j + {0..7} */
       A_OUT_LN_W = 4 + 8 * MAXL, A_OUT_LN_B, A_HD0_W, A_HD0_B, A_HD3_WT, A_HD3_B, A_CAL_A, A_CAL_B, A_X_MEAN, A_X_STD,
       A_S_IN_W, A_S_IN_B, A_S_LN_W, A_S_LN_B, A_SBLK };              /* slow block j: A_SBLK + 8*j + {B_*} */
enum { B_LN_W = 0, B_LN_B, B_WX, B_BX, B_RH, B_BH, B_GW, B_GB };
/* icfg slots */
enum { C_H = 0, C_HD, C_L, C_INKIND, C_INDIM, C_INNORM, C_OUTNORM, C_BLOCK, C_NIDX, C_IDX0 };
#define C_RANK 20                      /* lrgate bottleneck width (icfg slot after the bank indices) */
#define C_SH 21                        /* two-speed: slow-lane width S (0 = single-speed member) */
#define C_SL 22                        /* two-speed: slow-lane highway blocks */
#define C_MKCOL 23                     /* two-speed: marker column of the raw row x */
#define C_Q4 17                        /* int8 layout-1 builds (2026-11-10): bitmask of matrices stored as int4
                                          (1 input proj, 2 GRU Wx, 4 GRU Rh, 8 highway gate, 16 head hd0) */
/* fcfg slots */
enum { F_WT = 0, F_CLAMP = 1, F_MKV = 2, F_MKT = 3 };   /* F_MKV/F_MKT: marker value, tolerance */

/* exported API (ctypes) */
EXPORT int eng_api_version(void);
EXPORT int eng_arrays_per_model(void);
EXPORT int eng_icfg_len(void);
EXPORT int eng_fcfg_len(void);
EXPORT int eng_wf16(void);
EXPORT int eng_wfmt(void);
EXPORT int eng_i8_layout(void);
EXPORT int eng_q4_group(void);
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
#ifdef FAST_ACT
static inline v8 vrecip(v8 d) {
    v8 r = (v8)_mm256_rcp_ps((__m256)d);
    return r * (vset1(2.0f) - d * r);
}
static inline v8 vsigmoid(v8 x) { return vrecip(vset1(1.0f) + vexp(-x)); }
static inline v8 vtanh(v8 x) { return vset1(1.0f) - vset1(2.0f) * vrecip(vset1(1.0f) + vexp(x + x)); }
#else
static inline v8 vsigmoid(v8 x) { return vset1(1.0f) / (vset1(1.0f) + vexp(-x)); }
static inline v8 vtanh(v8 x) { return vset1(1.0f) - vset1(2.0f) / (vset1(1.0f) + vexp(x + x)); }
#endif

/* y[N] = b[N] + x @ W[K,N] with x given as nseg segments of seglen floats (K = nseg*seglen; segment s holds
 * rows s*seglen .. s*seglen+seglen-1). W packed tile-major: [N/64][K][64], then (N % 64 == 32) one 32-wide tail
 * tile [K][32]. N % 32 == 0; W, b, y 32-byte aligned.
 * The summation order (row 0..K-1) is that of one contiguous x, so results are bit-identical.
 * With -DWF16 the matrices are IEEE fp16 (converted with F16C), halving weight bytes per row. */
#if defined(WI8)
/* Two int8 kernels (2026-11-10). eng_i8_layout() tells the packer which one this build expects.
 * Layout 1 ('u8x', compiled where the target has AVX-VNNI or AVX512-VNNI+VL, i.e. -march=native on Alder Lake+,
 * Cascade Lake+, Zen 4+): W stored as uint8 (q + 128) in u[N/64][K/4][64][4] (4 consecutive input rows per output
 * column; tail tile u[K/4][32][4]) followed by the N float32 column scales. Per call x is quantised to int8 with one
 * scale (|xq| <= 127, round to nearest even) and vpdpbusd sums 4 u8*s8 products per lane into exact int32:
 *   acc[n] = sum_k (q[k,n] + 128) xq[k] = sum_k q[k,n] xq[k] + 128 sum_k xq[k]
 *   y[n]   = b[n] + s[n] * (xmax/127) * (acc[n] - 128 * xsum).
 * 32 MACs per instruction, no sign-extension (the layout-0 kernel is bound by one vpmovsxbw per 16 MACs).
 * Overflow bound: K * 255 * 127 < 2^31 for K <= 66000. Requires K % 4 == 0 (every K in this family is).
 * Layout 0 (other AVX2 targets, or -DI8_FORCE_LAYOUT0): the 2026-11-07 kernel, int16 activations (|xq| <= 8191),
 * q[N/64][K/2][64][2], vpmaddwd / vpdpwssd. Both kernels use exact integer accumulation and are deterministic. */
/* 2026-11-12 AVX2 EMULATION of vpdpbusd (I8_EMU): platform hosts are mixed and a non-VNNI host used to fall back to
 * layout 0 (int4 off, ~2x slower per row). With AVX2 only, layout 1 now runs with an EXACT emulation, so every host
 * computes the same integers as the VNNI build (bit-identical outputs):
 *   int4 nibbles u in [1,15] x int8 xq (|xq| <= 127): vpmaddubsw pair sums <= 2*15*127 = 3810 (no int16 saturation),
 *     lo+hi pair sums added in int16 (<= 7620), vpmaddwd with ones -> the same 4-row int32 sums as two vpdpbusd;
 *   int8 u = q + 128 in [1,255] would saturate vpmaddubsw (2*255*127 > 32767), so the kernel uses q = u ^ 0x80 and the
 *     sign trick |xq| * sign(q, xq) (pair sums <= 2*127*127 = 32258, exact) and skips the 128*xsum correction.
 * -DI8_FORCE_EMU selects the emulation on a VNNI host too (testing); -DI8_NO_EMU restores the old layout-0 fallback. */
#if !defined(I8_FORCE_LAYOUT0) && !defined(I8_FORCE_EMU) && ((defined(__AVX512VNNI__) && defined(__AVX512VL__)) || defined(__AVXVNNI__))
#define I8_LAYOUT 1
#elif !defined(I8_FORCE_LAYOUT0) && !defined(I8_NO_EMU) && defined(__AVX2__)
#define I8_LAYOUT 1
#define I8_EMU 1
#else
#define I8_LAYOUT 0
#endif
#if I8_LAYOUT == 1
#if defined(I8_EMU)
#define U8_DOT(acc, wu8, xp) _mm256_add_epi32((acc), _mm256_madd_epi16(_mm256_maddubs_epi16((wu8), (xp)), _mm256_set1_epi16(1)))
#define I8_DOT(acc, wu8, xp, xa) _mm256_add_epi32((acc), _mm256_madd_epi16(_mm256_maddubs_epi16((xa),         _mm256_sign_epi8(_mm256_xor_si256((wu8), _mm256_set1_epi8((char)0x80)), (xp))), _mm256_set1_epi16(1)))
#define I8_CORR(xsum) 0
#else
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
#define U8_DOT(acc, wu8, xp) _mm256_dpbusd_epi32((acc), (wu8), (xp))
#else
#define U8_DOT(acc, wu8, xp) _mm256_dpbusd_avx_epi32((acc), (wu8), (xp))
#endif
#define I8_DOT(acc, wu8, xp, xa) U8_DOT((acc), (wu8), (xp))
#define I8_CORR(xsum) (128 * (xsum))
#endif
static int8_t S_xq8[2048 + 64] __attribute__((aligned(32)));

/* activation quantisation for the layout-1 kernels: fills S_xq8[0..K), returns 0 when any input is non-finite */
static inline int quant8(const float *const *xs, int nseg, int seglen, float *inv_out, int32_t *xsum_out) {
#ifdef VEC_PRELUDE
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 fmax = _mm256_set1_ps(3.402823466e+38f);
    __m256 vm = _mm256_setzero_ps(), bad = _mm256_setzero_ps();
    for (int sg = 0; sg < nseg; ++sg) {
        const float *x = xs[sg];
        for (int i = 0; i < seglen; i += 8) {
            const __m256 v = _mm256_and_ps(_mm256_loadu_ps(x + i), absm);
            bad = _mm256_or_ps(bad, _mm256_cmp_ps(v, fmax, _CMP_NLE_UQ));
            vm = _mm256_max_ps(vm, v);
        }
    }
    if (_mm256_movemask_ps(bad)) return 0;
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vm), _mm256_extractf128_ps(vm, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
    const float mx = _mm_cvtss_f32(m4);
    const float qs = mx > 0.f ? 127.f / mx : 0.f;
    *inv_out = mx > 0.f ? mx / 127.f : 0.f;
    const __m256 vqs = _mm256_set1_ps(qs);
    __m256i vs = _mm256_setzero_si256();
    int k = 0;
    for (int sg = 0; sg < nseg; ++sg) {
        const float *x = xs[sg];
        for (int i = 0; i < seglen; i += 8, k += 8) {
            const __m256i q = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + i), vqs));
            vs = _mm256_add_epi32(vs, q);
            const __m128i w16 = _mm_packs_epi32(_mm256_castsi256_si128(q), _mm256_extracti128_si256(q, 1));
            _mm_storel_epi64((__m128i *)(S_xq8 + k), _mm_packs_epi16(w16, w16));
        }
    }
    __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(vs), _mm256_extracti128_si256(vs, 1));
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
    *xsum_out = _mm_cvtsi128_si32(s4);
    return 1;
#else
    float mx = 0.f;
    int finite = 1;
    for (int sg = 0; sg < nseg; ++sg)
        for (int i = 0; i < seglen; ++i) {
            float v = xs[sg][i];
            if (!isfinite(v)) finite = 0;
            v = fabsf(v);
            if (v > mx) mx = v;
        }
    if (!finite) return 0;
    const float qs = mx > 0.f ? 127.f / mx : 0.f;
    *inv_out = mx > 0.f ? mx / 127.f : 0.f;
    int k = 0;
    int32_t xsum = 0;
    for (int sg = 0; sg < nseg; ++sg)
        for (int i = 0; i < seglen; ++i) {
            const int v = (int)lrintf(xs[sg][i] * qs);
            S_xq8[k++] = (int8_t)v;
            xsum += v;
        }
    *xsum_out = xsum;
    return 1;
#endif
}
static void matvec_s(const void *Wv, const float *restrict b, const float *const *xs, int nseg, int seglen, int N,
                     float *restrict y) {
    const uint8_t *Wq = (const uint8_t *)Wv;
    const int K = nseg * seglen;
    const float *s = (const float *)(Wq + (size_t)K * (size_t)N);
    PB(tp0)
    float inv;
    int32_t xsum;
    if (!quant8(xs, nseg, seglen, &inv, &xsum)) {    /* propagate NaN so the member's NaN guard resets it */
        for (int j = 0; j < N; ++j) y[j] = NAN;
        return;
    }
    PE(tp0, 2)
    PB(tp1)
    const __m256i vcorr = _mm256_set1_epi32(I8_CORR(xsum));
    const __m256 vinv = _mm256_set1_ps(inv);
    for (int t = 0; t < N / TILE; ++t) {
        const uint8_t *w = Wq + (size_t)t * (size_t)K * TILE;
        __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        for (int i = 0; i < K; i += 4, w += 4 * TILE) {   /* 64 columns x 4 rows = 256 bytes per row quad */
            const __m256i xp = _mm256_set1_epi32(*(const int32_t *)(S_xq8 + i));
            const __m256i xa = _mm256_abs_epi8(xp); (void)xa;
            a0 = I8_DOT(a0, _mm256_load_si256((const __m256i *)(w + 0)), xp, xa);
            a1 = I8_DOT(a1, _mm256_load_si256((const __m256i *)(w + 32)), xp, xa);
            a2 = I8_DOT(a2, _mm256_load_si256((const __m256i *)(w + 64)), xp, xa);
            a3 = I8_DOT(a3, _mm256_load_si256((const __m256i *)(w + 96)), xp, xa);
            a4 = I8_DOT(a4, _mm256_load_si256((const __m256i *)(w + 128)), xp, xa);
            a5 = I8_DOT(a5, _mm256_load_si256((const __m256i *)(w + 160)), xp, xa);
            a6 = I8_DOT(a6, _mm256_load_si256((const __m256i *)(w + 192)), xp, xa);
            a7 = I8_DOT(a7, _mm256_load_si256((const __m256i *)(w + 224)), xp, xa);
        }
        const __m256i acc[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
        for (int q = 0; q < 8; ++q) {
            const int o = t * TILE + 8 * q;
            const __m256 sc = _mm256_mul_ps(_mm256_load_ps(s + o), vinv);
            const __m256 v = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc[q], vcorr));
            _mm256_store_ps(y + o, _mm256_add_ps(_mm256_load_ps(b + o), _mm256_mul_ps(v, sc)));
        }
    }
    if (N % TILE) {                                  /* 32-wide tail tile (N % 64 == 32), packed u[K/4][32][4] */
        const int t = N / TILE;
        const uint8_t *w = Wq + (size_t)t * (size_t)K * TILE;
        __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
        for (int i = 0; i < K; i += 4, w += 2 * TILE) {   /* 32 columns x 4 rows = 128 bytes per row quad */
            const __m256i xp = _mm256_set1_epi32(*(const int32_t *)(S_xq8 + i));
            const __m256i xa = _mm256_abs_epi8(xp); (void)xa;
            a0 = I8_DOT(a0, _mm256_load_si256((const __m256i *)(w + 0)), xp, xa);
            a1 = I8_DOT(a1, _mm256_load_si256((const __m256i *)(w + 32)), xp, xa);
            a2 = I8_DOT(a2, _mm256_load_si256((const __m256i *)(w + 64)), xp, xa);
            a3 = I8_DOT(a3, _mm256_load_si256((const __m256i *)(w + 96)), xp, xa);
        }
        const __m256i acc[4] = {a0, a1, a2, a3};
        for (int q = 0; q < 4; ++q) {
            const int o = t * TILE + 8 * q;
            const __m256 sc = _mm256_mul_ps(_mm256_load_ps(s + o), vinv);
            const __m256 v = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc[q], vcorr));
            _mm256_store_ps(y + o, _mm256_add_ps(_mm256_load_ps(b + o), _mm256_mul_ps(v, sc)));
        }
    }
    PE(tp1, 3)
}
/* int4 matrices (2026-11-10, layout 1 only; per-matrix opt-in via icfg[C_Q4] bits): W stored as nibbles u = q + 8
 * (q in [-7, 7], symmetric scale per 64-row GROUP per output column) in u[N/64][K/8][64][4] bytes: byte (col n, r) of
 * row quad-pair p holds row 8p+r in the low nibble and row 8p+4+r in the high nibble; tail tile u[K/8][32][4]; then
 * the float32 group scales s[G][N], G = ceil(K/64) (the last group may be shorter). Per group:
 *   acc_g[n] = sum_{rows in g} (q+8) xq = sum q xq + 8 * xsum_g,   y = b + sum_g s[g][n] * inv * (acc_g[n] - 8 xsum_g).
 * Half the weight bytes of int8 (+1/16 for the scales), same vpdpbusd path (nibbles unpacked with and/shift).
 * K % 8 == 0 required (every K in this family is). */
#define Q4G 64                         /* rows per int4 scale group (multiple of 8; must equal the packer's Q4_GROUP) */
static int32_t S_gsum[(MAXIN + Q4G - 1) / Q4G + 1];

static inline void gsums8(int K, int G) {            /* S_gsum[g] = sum of S_xq8 over 64-row group g */
#ifdef VEC_PRELUDE
    const __m256i sgn = _mm256_set1_epi8((char)0x80), z = _mm256_setzero_si256();
    for (int g = 0; g < G; ++g) {
        const int r0 = g * Q4G, r1 = r0 + Q4G < K ? r0 + Q4G : K;
        if (r1 - r0 == 64) {
            __m256i a = _mm256_sad_epu8(_mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(S_xq8 + r0)), sgn), z);
            a = _mm256_add_epi64(a, _mm256_sad_epu8(_mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(S_xq8 + r0 + 32)), sgn), z));
            __m128i s2 = _mm_add_epi64(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
            s2 = _mm_add_epi64(s2, _mm_unpackhi_epi64(s2, s2));
            S_gsum[g] = (int32_t)_mm_cvtsi128_si64(s2) - 128 * 64;
        } else {
            int32_t t = 0;
            for (int i = r0; i < r1; ++i) t += S_xq8[i];
            S_gsum[g] = t;
        }
    }
#else
    for (int g = 0; g < G; ++g) S_gsum[g] = 0;
    for (int k = 0; k < K; ++k) S_gsum[k / Q4G] += S_xq8[k];
#endif
}
static void matvec4_s(const void *Wv, const float *restrict b, const float *const *xs, int nseg, int seglen, int N,
                      float *restrict y) {
    const uint8_t *Wq = (const uint8_t *)Wv;
    const int K = nseg * seglen;
    const int G = (K + Q4G - 1) / Q4G;
    const float *s = (const float *)(Wq + (size_t)K * (size_t)N / 2);
    PB(tp0)
    float inv;
    int32_t xsum_unused;
    if (!quant8(xs, nseg, seglen, &inv, &xsum_unused)) {
        for (int j = 0; j < N; ++j) y[j] = NAN;
        return;
    }
    gsums8(K, G);
    PE(tp0, 2)
    PB(tp1)
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256 vinv = _mm256_set1_ps(inv);
#if defined(I8_EMU)
#define Q4STEP(aq, off) do { const __m256i wb_ = _mm256_load_si256((const __m256i *)(w + (off))); \
        const __m256i p_ = _mm256_add_epi16(_mm256_maddubs_epi16(_mm256_and_si256(wb_, m0f), xlo), \
                                            _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(wb_, 4), m0f), xhi)); \
        aq = _mm256_add_epi32(aq, _mm256_madd_epi16(p_, _mm256_set1_epi16(1))); } while (0)
#else
#define Q4STEP(aq, off) do { const __m256i wb_ = _mm256_load_si256((const __m256i *)(w + (off)));                 \
        aq = U8_DOT(aq, _mm256_and_si256(wb_, m0f), xlo);                                                           \
        aq = U8_DOT(aq, _mm256_and_si256(_mm256_srli_epi16(wb_, 4), m0f), xhi); } while (0)
#endif
#define Q4ACC(fq, aq, off) fq = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(aq, vcorr)),                    \
                                                 _mm256_mul_ps(_mm256_load_ps(sgp + (off)), vinv), fq)
    for (int t = 0; t < N / TILE; ++t) {
        const uint8_t *w = Wq + (size_t)t * (size_t)K * (TILE / 2);      /* tile: K/8 quad-pairs x 256 bytes */
        const int o0 = t * TILE;
        __m256 f0 = _mm256_load_ps(b + o0), f1 = _mm256_load_ps(b + o0 + 8), f2 = _mm256_load_ps(b + o0 + 16),
               f3 = _mm256_load_ps(b + o0 + 24), f4 = _mm256_load_ps(b + o0 + 32), f5 = _mm256_load_ps(b + o0 + 40),
               f6 = _mm256_load_ps(b + o0 + 48), f7 = _mm256_load_ps(b + o0 + 56);
        for (int g = 0; g < G; ++g) {
            const int r0 = g * Q4G, r1 = r0 + Q4G < K ? r0 + Q4G : K;
            __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
            for (int i = r0; i < r1; i += 8, w += 4 * TILE) {           /* one quad-pair: 64 cols x 8 rows = 256 B */
                const __m256i xlo = _mm256_set1_epi32(*(const int32_t *)(S_xq8 + i));
                const __m256i xhi = _mm256_set1_epi32(*(const int32_t *)(S_xq8 + i + 4));
                Q4STEP(a0, 0); Q4STEP(a1, 32); Q4STEP(a2, 64); Q4STEP(a3, 96);
                Q4STEP(a4, 128); Q4STEP(a5, 160); Q4STEP(a6, 192); Q4STEP(a7, 224);
            }
            const __m256i vcorr = _mm256_set1_epi32(8 * S_gsum[g]);
            const float *sgp = s + (size_t)g * (size_t)N + o0;
            Q4ACC(f0, a0, 0); Q4ACC(f1, a1, 8); Q4ACC(f2, a2, 16); Q4ACC(f3, a3, 24);
            Q4ACC(f4, a4, 32); Q4ACC(f5, a5, 40); Q4ACC(f6, a6, 48); Q4ACC(f7, a7, 56);
        }
        _mm256_store_ps(y + o0, f0); _mm256_store_ps(y + o0 + 8, f1); _mm256_store_ps(y + o0 + 16, f2);
        _mm256_store_ps(y + o0 + 24, f3); _mm256_store_ps(y + o0 + 32, f4); _mm256_store_ps(y + o0 + 40, f5);
        _mm256_store_ps(y + o0 + 48, f6); _mm256_store_ps(y + o0 + 56, f7);
    }
    if (N % TILE) {                                  /* 32-wide tail tile, u[K/8][32][4] (128 B per quad-pair) */
        const int t = N / TILE;
        const uint8_t *w = Wq + (size_t)t * (size_t)K * (TILE / 2);
        const int o0 = t * TILE;
        __m256 f0 = _mm256_load_ps(b + o0), f1 = _mm256_load_ps(b + o0 + 8), f2 = _mm256_load_ps(b + o0 + 16),
               f3 = _mm256_load_ps(b + o0 + 24);
        for (int g = 0; g < G; ++g) {
            const int r0 = g * Q4G, r1 = r0 + Q4G < K ? r0 + Q4G : K;
            __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
            for (int i = r0; i < r1; i += 8, w += 2 * TILE) {
                const __m256i xlo = _mm256_set1_epi32(*(const int32_t *)(S_xq8 + i));
                const __m256i xhi = _mm256_set1_epi32(*(const int32_t *)(S_xq8 + i + 4));
                Q4STEP(a0, 0); Q4STEP(a1, 32); Q4STEP(a2, 64); Q4STEP(a3, 96);
            }
            const __m256i vcorr = _mm256_set1_epi32(8 * S_gsum[g]);
            const float *sgp = s + (size_t)g * (size_t)N + o0;
            Q4ACC(f0, a0, 0); Q4ACC(f1, a1, 8); Q4ACC(f2, a2, 16); Q4ACC(f3, a3, 24);
        }
        _mm256_store_ps(y + o0, f0); _mm256_store_ps(y + o0 + 8, f1); _mm256_store_ps(y + o0 + 16, f2);
        _mm256_store_ps(y + o0 + 24, f3);
    }
    PE(tp1, 3)
#undef Q4STEP
#undef Q4ACC
}
#define I8_Q4_OK 1
#else   /* I8_LAYOUT == 0: int16 activations, row pairs (2026-11-07) */
/* acc += madd(w16, xp): one fused VNNI instruction where the compiler targets it (AVX-VNNI on Alder Lake+, AVX512-VNNI
 * + VL on Cascade Lake+/Zen 4; -march=native enables it), else vpmaddwd + vpaddd. Both are exact (non-saturating)
 * int32 arithmetic, so every path gives bit-identical results. */
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
#define I8_DOT(acc, w16, xp) _mm256_dpwssd_epi32((acc), (w16), (xp))
#elif defined(__AVXVNNI__)
#define I8_DOT(acc, w16, xp) _mm256_dpwssd_avx_epi32((acc), (w16), (xp))
#else
#define I8_DOT(acc, w16, xp) _mm256_add_epi32((acc), _mm256_madd_epi16((w16), (xp)))
#endif
static int16_t S_xq[2048 + 16] __attribute__((aligned(32)));
static void matvec_s(const void *Wv, const float *restrict b, const float *const *xs, int nseg, int seglen, int N,
                     float *restrict y) {
    const int8_t *Wq = (const int8_t *)Wv;
    const int K = nseg * seglen;
    const float *s = (const float *)(Wq + (size_t)K * (size_t)N);
    float mx = 0.f;
    int finite = 1;
    for (int sg = 0; sg < nseg; ++sg)
        for (int i = 0; i < seglen; ++i) {
            float v = xs[sg][i];
            if (!isfinite(v)) finite = 0;
            v = fabsf(v);
            if (v > mx) mx = v;
        }
    if (!finite) {                                   /* propagate NaN so the member's NaN guard resets it */
        for (int j = 0; j < N; ++j) y[j] = NAN;
        return;
    }
    const float qs = mx > 0.f ? 8191.f / mx : 0.f;
    const float inv = mx > 0.f ? mx / 8191.f : 0.f;
    int k = 0;
    for (int sg = 0; sg < nseg; ++sg)
        for (int i = 0; i < seglen; ++i) S_xq[k++] = (int16_t)lrintf(xs[sg][i] * qs);
    const __m256 vinv = _mm256_set1_ps(inv);
    for (int t = 0; t < N / TILE; ++t) {
        const int8_t *w = Wq + (size_t)t * (size_t)K * TILE;
        __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        for (int i = 0; i < K; i += 2, w += 2 * TILE) {
            const __m256i xp = _mm256_set1_epi32(*(const int32_t *)(S_xq + i));
            a0 = I8_DOT(a0, _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(w + 0))), xp);
            a1 = I8_DOT(a1, _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(w + 16))), xp);
            a2 = I8_DOT(a2, _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(w + 32))), xp);
            a3 = I8_DOT(a3, _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(w + 48))), xp);
            a4 = I8_DOT(a4, _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(w + 64))), xp);
            a5 = I8_DOT(a5, _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(w + 80))), xp);
            a6 = I8_DOT(a6, _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(w + 96))), xp);
            a7 = I8_DOT(a7, _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(w + 112))), xp);
        }
        const __m256i acc[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
        for (int q = 0; q < 8; ++q) {
            const int o = t * TILE + 8 * q;
            const __m256 sc = _mm256_mul_ps(_mm256_load_ps(s + o), vinv);
            _mm256_store_ps(y + o, _mm256_add_ps(_mm256_load_ps(b + o), _mm256_mul_ps(_mm256_cvtepi32_ps(acc[q]), sc)));
        }
    }
    if (N % TILE) {                                  /* 32-wide tail tile (N % 64 == 32), packed q[K/2][32][2] */
        const int t = N / TILE;
        const int8_t *w = Wq + (size_t)t * (size_t)K * TILE;
        __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
        for (int i = 0; i < K; i += 2, w += TILE) {  /* 32 columns x 2 rows = 64 bytes per row pair */
            const __m256i xp = _mm256_set1_epi32(*(const int32_t *)(S_xq + i));
            a0 = I8_DOT(a0, _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(w + 0))), xp);
            a1 = I8_DOT(a1, _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(w + 16))), xp);
            a2 = I8_DOT(a2, _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(w + 32))), xp);
            a3 = I8_DOT(a3, _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(w + 48))), xp);
        }
        const __m256i acc[4] = {a0, a1, a2, a3};
        for (int q = 0; q < 4; ++q) {
            const int o = t * TILE + 8 * q;
            const __m256 sc = _mm256_mul_ps(_mm256_load_ps(s + o), vinv);
            _mm256_store_ps(y + o, _mm256_add_ps(_mm256_load_ps(b + o), _mm256_mul_ps(_mm256_cvtepi32_ps(acc[q]), sc)));
        }
    }
}
#endif  /* I8_LAYOUT */
#elif defined(WF16)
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
    if (N % TILE) {                                  /* 32-wide tail tile (N % 64 == 32), packed [K][32] */
        const int t = N / TILE;
        const __m128i *w = (const __m128i *)(Wp + (size_t)t * (size_t)K * TILE);
        const v8 *bb = (const v8 *)(b + t * TILE);
        v8 a0 = bb[0], a1 = bb[1], a2 = bb[2], a3 = bb[3];
        for (int sg = 0; sg < nseg; ++sg) {
            const float *x = xs[sg];
            for (int i = 0; i < seglen; ++i, w += 4) {
                v8 xi = vset1(x[i]);
                a0 = vfma(xi, (v8)_mm256_cvtph_ps(_mm_load_si128(w + 0)), a0); a1 = vfma(xi, (v8)_mm256_cvtph_ps(_mm_load_si128(w + 1)), a1);
                a2 = vfma(xi, (v8)_mm256_cvtph_ps(_mm_load_si128(w + 2)), a2); a3 = vfma(xi, (v8)_mm256_cvtph_ps(_mm_load_si128(w + 3)), a3);
            }
        }
        v8 *o = (v8 *)(y + t * TILE);
        o[0] = a0; o[1] = a1; o[2] = a2; o[3] = a3;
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
    if (N % TILE) {                                  /* 32-wide tail tile (N % 64 == 32), packed [K][32] */
        const int t = N / TILE;
        const v8 *w = (const v8 *)(Wp + (size_t)t * (size_t)K * TILE);
        const v8 *bb = (const v8 *)(b + t * TILE);
        v8 a0 = bb[0], a1 = bb[1], a2 = bb[2], a3 = bb[3];
        for (int sg = 0; sg < nseg; ++sg) {
            const float *x = xs[sg];
            for (int i = 0; i < seglen; ++i, w += 4) {
                v8 xi = vset1(x[i]);
                a0 = vfma(xi, w[0], a0); a1 = vfma(xi, w[1], a1); a2 = vfma(xi, w[2], a2); a3 = vfma(xi, w[3], a3);
            }
        }
        v8 *o = (v8 *)(y + t * TILE);
        o[0] = a0; o[1] = a1; o[2] = a2; o[3] = a3;
    }
}
#endif
/* float32 slots one packed K x N matrix occupies in this build's weight format (consecutive packed matrices) */
static size_t packed_floats(int K, int N) {
#if defined(WI8)
    return ((size_t)K * (size_t)N + 4 * (size_t)N) / 4;        /* int8 bytes + N float32 column scales */
#elif defined(WF16)
    return (size_t)K * (size_t)N / 2;
#else
    return (size_t)K * (size_t)N;
#endif
}
static void matvec(const void *W, const float *restrict b, const float *x, int K, int N, float *restrict y) {
    const float *xs[1];
    xs[0] = x;
    matvec_s(W, b, xs, 1, K, N, y);
}
#ifndef I8_Q4_OK
#define I8_Q4_OK 0
#define matvec4_s matvec_s
#endif
#if I8_Q4_OK
static void matvec4(const void *W, const float *restrict b, const float *x, int K, int N, float *restrict y) {
    const float *xs[1];
    xs[0] = x;
    matvec4_s(W, b, xs, 1, K, N, y);
}
#else
#define matvec4 matvec
#endif
/* per-matrix int4 opt-in (icfg[C_Q4] bits) */
#define MVQ(bit, W, b, x, K, N, y) do { if (m->q4 & (bit)) matvec4((W), (b), (x), (K), (N), (y)); \
                                        else matvec((W), (b), (x), (K), (N), (y)); } while (0)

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
/* weight format: 0 = fp32, 1 = fp16, 2 = int8 (engine3) */
EXPORT int eng_wfmt(void) {
#if defined(WI8)
    return 2;
#elif defined(WF16)
    return 1;
#else
    return 0;
#endif
}
/* bit 0: FMA used, bit 1: F16C, bit 2: AVX, bit 3: AVX2, bit 4: AVX-512F (compile-time) */
/* int8 weight layout this build expects (see the WI8 section): 0 = row pairs / int16 activations,
 * 1 = row quads as uint8 (q + 128) / int8 activations (VNNI); -1 = not an int8 build */
EXPORT int eng_i8_layout(void) {
#if defined(WI8)
    return I8_LAYOUT;
#else
    return -1;
#endif
}
EXPORT int eng_q4_group(void) {
#if defined(WI8) && I8_Q4_OK
    return Q4G;
#else
    return 0;
#endif
}
EXPORT int eng_isa(void) {
    int r = 0;
#if defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__))
    r |= 32;
#endif
#if defined(WI8) && defined(I8_EMU)
    r |= 64;                                       /* AVX2 emulation of the VNNI int8/int4 kernels */
#endif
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

#ifdef VEC_LN
static inline float hsum8f(__m256 v) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    a = _mm_add_ss(a, _mm_shuffle_ps(a, a, 1));
    return _mm_cvtss_f32(a);
}
static void layernorm(const float *x, const float *w, const float *b, int n, float *y) {   /* n % 8 == 0 */
    PB(tl)
    __m256 s0 = _mm256_setzero_ps(), s1 = s0;
    int i = 0;
    for (; i + 16 <= n; i += 16) { s0 = _mm256_add_ps(s0, _mm256_loadu_ps(x + i)); s1 = _mm256_add_ps(s1, _mm256_loadu_ps(x + i + 8)); }
    for (; i < n; i += 8) s0 = _mm256_add_ps(s0, _mm256_loadu_ps(x + i));
    const float mu = hsum8f(_mm256_add_ps(s0, s1)) / (float)n;
    const __m256 vmu = _mm256_set1_ps(mu);
    s0 = _mm256_setzero_ps(); s1 = s0;
    for (i = 0; i + 16 <= n; i += 16) {
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(x + i), vmu), d1 = _mm256_sub_ps(_mm256_loadu_ps(x + i + 8), vmu);
        s0 = _mm256_add_ps(s0, _mm256_mul_ps(d0, d0)); s1 = _mm256_add_ps(s1, _mm256_mul_ps(d1, d1));
    }
    for (; i < n; i += 8) { const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(x + i), vmu); s0 = _mm256_add_ps(s0, _mm256_mul_ps(d0, d0)); }
    const float var = hsum8f(_mm256_add_ps(s0, s1)) / (float)n;
    const __m256 vinv = _mm256_set1_ps(1.0f / sqrtf(var + 1e-5f));
    for (i = 0; i < n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i), vmu), vinv),
                                                            _mm256_loadu_ps(w + i)), _mm256_loadu_ps(b + i)));
    PE(tl, 1)
}
static void layernorm_s(const float *const *xs, int nseg, const float *w, const float *b, float *y) {   /* NF % 8 == 0 */
    PB(tl)
    const int n = nseg * NF;
    __m256 s0 = _mm256_setzero_ps(), s1 = s0;
    for (int sg = 0; sg < nseg; ++sg)
        for (int i = 0; i < NF; i += 16) { s0 = _mm256_add_ps(s0, _mm256_loadu_ps(xs[sg] + i)); s1 = _mm256_add_ps(s1, _mm256_loadu_ps(xs[sg] + i + 8)); }
    const float mu = hsum8f(_mm256_add_ps(s0, s1)) / (float)n;
    const __m256 vmu = _mm256_set1_ps(mu);
    s0 = _mm256_setzero_ps(); s1 = s0;
    for (int sg = 0; sg < nseg; ++sg)
        for (int i = 0; i < NF; i += 16) {
            const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(xs[sg] + i), vmu), d1 = _mm256_sub_ps(_mm256_loadu_ps(xs[sg] + i + 8), vmu);
            s0 = _mm256_add_ps(s0, _mm256_mul_ps(d0, d0)); s1 = _mm256_add_ps(s1, _mm256_mul_ps(d1, d1));
        }
    const float var = hsum8f(_mm256_add_ps(s0, s1)) / (float)n;
    const __m256 vinv = _mm256_set1_ps(1.0f / sqrtf(var + 1e-5f));
    for (int sg = 0; sg < nseg; ++sg)
        for (int i = 0; i < NF; i += 8) {
            const int j = sg * NF + i;
            _mm256_storeu_ps(y + j, _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(xs[sg] + i), vmu), vinv),
                                                                _mm256_loadu_ps(w + j)), _mm256_loadu_ps(b + j)));
        }
    PE(tl, 1)
}
#else
static void layernorm(const float *x, const float *w, const float *b, int n, float *y) {
    PB(tl)
    float mu = 0.f, var = 0.f;
    for (int i = 0; i < n; ++i) mu += x[i];
    mu /= (float)n;
    for (int i = 0; i < n; ++i) { float d = x[i] - mu; var += d * d; }
    var /= (float)n;
    float inv = 1.0f / sqrtf(var + 1e-5f);
    for (int i = 0; i < n; ++i) y[i] = (x[i] - mu) * inv * w[i] + b[i];
    PE(tl, 1)
}

/* layernorm over nseg segments of NF floats (same summation order as one contiguous vector) -> y contiguous */
static void layernorm_s(const float *const *xs, int nseg, const float *w, const float *b, float *y) {
    PB(tl)
    const int n = nseg * NF;
    float mu = 0.f, var = 0.f;
    for (int sg = 0; sg < nseg; ++sg) for (int i = 0; i < NF; ++i) mu += xs[sg][i];
    mu /= (float)n;
    for (int sg = 0; sg < nseg; ++sg) for (int i = 0; i < NF; ++i) { float d = xs[sg][i] - mu; var += d * d; }
    var /= (float)n;
    float inv = 1.0f / sqrtf(var + 1e-5f);
    for (int sg = 0; sg < nseg; ++sg)
        for (int i = 0; i < NF; ++i) { int j = sg * NF + i; y[j] = (xs[sg][i] - mu) * inv * w[j] + b[j]; }
    PE(tl, 1)
}
#endif

typedef struct {
    int H, Hd, L, in_kind, in_dim, in_norm, out_norm, block, nidx, idx[MAXIDX], rank, q4;
    float wt, clampv;
    const float *in_ln_w, *in_ln_b, *ip_W, *ip_b;
    const float *ln_w[MAXL], *ln_b[MAXL], *Wx[MAXL], *bx[MAXL], *Rh[MAXL], *bh[MAXL], *gW[MAXL], *gb[MAXL];
    const float *gd[MAXL], *gu[MAXL];                       /* lrgate: down [2H,r] and up [r,H] packed matrices */
    const float *out_ln_w, *out_ln_b, *hd0_W, *hd0_b, *hd3_Wt, *hd3_b, *cal_a, *cal_b, *x_mean, *x_std;
    float *h[MAXL];
    int SH, SL, mkcol;                                       /* two-speed slow lane (SH = 0: none) */
    float mkv, mkt;
    const float *s_in_W, *s_in_b, *s_out_w, *s_out_b;
    const float *s_lnw[MAXL], *s_lnb[MAXL], *s_Wx[MAXL], *s_bx[MAXL], *s_Rh[MAXL], *s_bh[MAXL], *s_gW[MAXL], *s_gb[MAXL];
    float *sh[MAXL], *slast;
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
static float S_t[MAXH] __attribute__((aligned(32))), S_zero[MAXH] __attribute__((aligned(32)));   /* lrgate bottleneck */
static float S_su[MAXH] __attribute__((aligned(32)));                          /* two-speed: slow-lane stream */
static float S_sin[MAXH + MAXIN] __attribute__((aligned(32)));                 /* two-speed: [o | a] slow input */
static float S_hc[2 * MAXH] __attribute__((aligned(32)));                      /* two-speed: [o | slast] head input */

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
        if (H < TILE || H > MAXH || H % (TILE / 2)) return NULL;   /* H % 32: 32-wide tail tile (2026-11-09) */
        if (Hd < TILE || Hd > MAXHD || Hd % TILE) return NULL;
        if (L < 1 || L > MAXL) return NULL;
        if ((c[C_INNORM] | c[C_OUTNORM]) & ~1) return NULL;
        if (c[C_BLOCK] < 0 || c[C_BLOCK] > 3) return NULL;
        if (c[C_BLOCK] == 3 && (c[C_RANK] < TILE || c[C_RANK] > MAXH || c[C_RANK] % TILE)) return NULL;
        if (c[C_Q4] & ~31) return NULL;
        if (c[C_Q4] && !I8_Q4_OK) return NULL;                  /* int4 matrices need the layout-1 int8 build */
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
            if ((c[C_BLOCK] == 0 || c[C_BLOCK] == 3) && (bo[B_LN_W] < 0 || bo[B_LN_B] < 0 || bo[B_GW] < 0 || bo[B_GB] < 0)) return NULL;
            if (c[C_BLOCK] == 2 && (bo[B_LN_W] < 0 || bo[B_LN_B] < 0 || bo[B_GB] < 0)) return NULL;
        }
        tot += (long long)L * (long long)H;
        const int SH = c[C_SH];
        if (SH != 0) {                                          /* two-speed slow lane */
            if (SH < TILE || SH > MAXH || SH % TILE) return NULL;
            if (c[C_SL] < 1 || c[C_SL] > MAXL) return NULL;
            if (c[C_INKIND] != 0 || c[C_MKCOL] < 0 || c[C_MKCOL] >= NF) return NULL;
            if (!(fcfg[(size_t)k * FCFG + F_MKT] > 0.f)) return NULL;
            if (o[A_S_IN_W] < 0 || o[A_S_IN_B] < 0 || o[A_S_LN_W] < 0 || o[A_S_LN_B] < 0) return NULL;
            for (int j = 0; j < c[C_SL]; ++j)
                for (int q = 0; q < 8; ++q)
                    if (o[A_SBLK + 8 * j + q] < 0) return NULL;
            tot += (long long)(c[C_SL] + 1) * (long long)SH;
        }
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
        m->rank = m->block == 3 ? c[C_RANK] : 0;
        m->q4 = c[C_Q4];
        m->nidx = m->in_kind == 0 ? c[C_NIDX] : 0;
        for (int j = 0; j < m->nidx; ++j) m->idx[j] = c[C_IDX0 + j];
        m->wt = fcfg[(size_t)k * FCFG + F_WT]; m->clampv = fcfg[(size_t)k * FCFG + F_CLAMP];
        m->in_ln_w = P(A_IN_LN_W); m->in_ln_b = P(A_IN_LN_B); m->ip_W = P(A_IP_W); m->ip_b = P(A_IP_B);
        for (int j = 0; j < m->L; ++j) {
            const int b0 = A_BLK + 8 * j;
            m->ln_w[j] = P(b0 + B_LN_W); m->ln_b[j] = P(b0 + B_LN_B); m->Wx[j] = P(b0 + B_WX); m->bx[j] = P(b0 + B_BX);
            m->Rh[j] = P(b0 + B_RH); m->bh[j] = P(b0 + B_BH); m->gW[j] = P(b0 + B_GW); m->gb[j] = P(b0 + B_GB);
            if (m->block == 3) {
                m->gd[j] = m->gW[j];
                m->gu[j] = m->gW[j] + packed_floats(2 * m->H, m->rank);
            } else {
                m->gd[j] = m->gu[j] = 0;
            }
            m->h[j] = hp; hp += m->H;
        }
        m->out_ln_w = P(A_OUT_LN_W); m->out_ln_b = P(A_OUT_LN_B); m->hd0_W = P(A_HD0_W); m->hd0_b = P(A_HD0_B);
        m->hd3_Wt = P(A_HD3_WT); m->hd3_b = P(A_HD3_B); m->cal_a = P(A_CAL_A); m->cal_b = P(A_CAL_B);
        m->x_mean = P(A_X_MEAN); m->x_std = P(A_X_STD);
        m->SH = c[C_SH]; m->SL = m->SH ? c[C_SL] : 0; m->mkcol = m->SH ? c[C_MKCOL] : 0;
        m->mkv = fcfg[(size_t)k * FCFG + F_MKV]; m->mkt = fcfg[(size_t)k * FCFG + F_MKT];
        m->slast = 0;
        if (m->SH) {
            m->s_in_W = P(A_S_IN_W); m->s_in_b = P(A_S_IN_B); m->s_out_w = P(A_S_LN_W); m->s_out_b = P(A_S_LN_B);
            for (int j = 0; j < m->SL; ++j) {
                const int b0 = A_SBLK + 8 * j;
                m->s_lnw[j] = P(b0 + B_LN_W); m->s_lnb[j] = P(b0 + B_LN_B); m->s_Wx[j] = P(b0 + B_WX);
                m->s_bx[j] = P(b0 + B_BX); m->s_Rh[j] = P(b0 + B_RH); m->s_bh[j] = P(b0 + B_BH);
                m->s_gW[j] = P(b0 + B_GW); m->s_gb[j] = P(b0 + B_GB);
                m->sh[j] = hp; hp += m->SH;
            }
            m->slast = hp; hp += m->SH;
        }
    }
#undef P
    return e;
}

static void model_reset(Model *m) {
    for (int j = 0; j < m->L; ++j) memset(m->h[j], 0, sizeof(float) * (size_t)m->H);
    for (int j = 0; j < m->SL; ++j) memset(m->sh[j], 0, sizeof(float) * (size_t)m->SH);
    if (m->SH) memset(m->slast, 0, sizeof(float) * (size_t)m->SH);
}

/* two-speed slow lane, one marker row: S_hc[0:H] = fast output o; S_a = in_norm'd input (or the raw segments) */
static void slow_step(Model *m, const float *const *xs, int ns) {
    const int H = m->H, S = m->SH, D = m->in_dim;
    memcpy(S_sin, S_hc, sizeof(float) * (size_t)H);
    if (m->in_norm) memcpy(S_sin + H, S_a, sizeof(float) * (size_t)D);
    else for (int sg = 0; sg < ns; ++sg) memcpy(S_sin + H + sg * NF, xs[sg], sizeof(float) * NF);
    matvec(m->s_in_W, m->s_in_b, S_sin, H + D, S, S_su);
    for (int j = 0; j < m->SL; ++j) {                            /* highway blocks of width S */
        float *h = m->sh[j];
        layernorm(S_su, m->s_lnw[j], m->s_lnb[j], S, S_v);
        matvec(m->s_Wx[j], m->s_bx[j], S_v, S, 3 * S, S_gx);
        matvec(m->s_Rh[j], m->s_bh[j], h, S, 3 * S, S_gh);
        for (int i = 0; i < S; i += 8) {
            v8 z = vsigmoid(*(v8 *)(S_gx + i) + *(v8 *)(S_gh + i));
            v8 r = vsigmoid(*(v8 *)(S_gx + S + i) + *(v8 *)(S_gh + S + i));
            v8 n = vtanh(*(v8 *)(S_gx + 2 * S + i) + r * *(v8 *)(S_gh + 2 * S + i));
            v8 hv = *(v8 *)(h + i);
            *(v8 *)(h + i) = n + z * (hv - n);
        }
        memcpy(S_cat, S_su, sizeof(float) * (size_t)S);
        memcpy(S_cat + S, h, sizeof(float) * (size_t)S);
        matvec(m->s_gW[j], m->s_gb[j], S_cat, 2 * S, S, S_g);
        for (int i = 0; i < S; i += 8) {
            v8 g = vsigmoid(*(v8 *)(S_g + i));
            v8 u = *(v8 *)(S_su + i);
            *(v8 *)(S_su + i) = u + g * (*(v8 *)(h + i) - u);
        }
    }
    layernorm(S_su, m->s_out_w, m->s_out_b, S, m->slast);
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
        MVQ(1, m->ip_W, m->ip_b, S_a, m->in_dim, H, S_u);
    } else if (m->q4 & 1) {
        matvec4_s(m->ip_W, m->ip_b, xs, ns, NF, H, S_u);
    } else {
        matvec_s(m->ip_W, m->ip_b, xs, ns, NF, H, S_u);
    }
    for (int j = 0; j < m->L; ++j) {
        float *h = m->h[j];
        const float *src = S_u;
        if (m->block != 1) { layernorm(S_u, m->ln_w[j], m->ln_b[j], H, S_v); src = S_v; }   /* all but 'plain' */
        MVQ(2, m->Wx[j], m->bx[j], src, H, 3 * H, S_gx);
        MVQ(4, m->Rh[j], m->bh[j], h, H, 3 * H, S_gh);
        { PB(ta)
        for (int i = 0; i < H; i += 8) {           /* ONNX gate order z, r, h ; linear_before_reset=1 */
            v8 z = vsigmoid(*(v8 *)(S_gx + i) + *(v8 *)(S_gh + i));
            v8 r = vsigmoid(*(v8 *)(S_gx + H + i) + *(v8 *)(S_gh + H + i));
            v8 n = vtanh(*(v8 *)(S_gx + 2 * H + i) + r * *(v8 *)(S_gh + 2 * H + i));
            v8 hv = *(v8 *)(h + i);
            *(v8 *)(h + i) = n + z * (hv - n);
        }
        PE(ta, 4) }
        if (m->block == 0 || m->block == 3) {
            memcpy(S_cat, S_u, sizeof(float) * (size_t)H);
            memcpy(S_cat + H, h, sizeof(float) * (size_t)H);
            if (m->block == 0) {
                MVQ(8, m->gW[j], m->gb[j], S_cat, 2 * H, H, S_g);
            } else {                                             /* rank-r bottleneck: Wd (no bias), then Wu + bg */
                matvec(m->gd[j], S_zero, S_cat, 2 * H, m->rank, S_t);
                matvec(m->gu[j], m->gb[j], S_t, m->rank, H, S_g);
            }
            { PB(tg)
            for (int i = 0; i < H; i += 8) {
                v8 g = vsigmoid(*(v8 *)(S_g + i));
                v8 u = *(v8 *)(S_u + i);
                *(v8 *)(S_u + i) = u + g * (*(v8 *)(h + i) - u);
            }
            PE(tg, 4) }
        } else if (m->block == 2) {                              /* resscale: u += s * h */
            const float *sc = m->gb[j];
            for (int i = 0; i < H; i += 8) {
                v8 u = *(v8 *)(S_u + i);
                *(v8 *)(S_u + i) = u + *(const v8 *)(sc + i) * *(v8 *)(h + i);
            }
        } else {
            memcpy(S_u, h, sizeof(float) * (size_t)H);
        }
    }
    const float *o = S_u;
    if (m->out_norm) { layernorm(S_u, m->out_ln_w, m->out_ln_b, H, S_v); o = S_v; }
    int hin = H;
    if (m->SH) {                                                 /* two-speed: head reads [o | slast] */
        memcpy(S_hc, o, sizeof(float) * (size_t)H);              /* (S_v is reused by the slow lane) */
        if (fabsf(S_x[m->mkcol] - m->mkv) < m->mkt) slow_step(m, xs, ns);
        memcpy(S_hc + H, m->slast, sizeof(float) * (size_t)m->SH);
        o = S_hc; hin = H + m->SH;
    }
    MVQ(16, m->hd0_W, m->hd0_b, o, hin, Hd, S_hd);
    PB(th)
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
    PE(th, 5)
    if (bad) model_reset(m);
}

static void features(Engine *e, const float *x, int reset) {
    PB(tf)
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
    PE(tf, 0)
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

#ifdef PROF
EXPORT void eng_prof(unsigned long long *out, int reset) {
    for (int i = 0; i < 8; ++i) { out[i] = T_sec[i]; if (reset) T_sec[i] = 0; }
}
EXPORT unsigned long long eng_tsc(void) { return __rdtsc(); }
#endif
