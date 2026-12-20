/* Row-by-row inference for the models of train.py:
 *     [causal convolutions ->] stacked GRU [-> attention over past states] -> linear head.
 * solution.py compiles this file with the C compiler of the machine it runs on and falls
 * back to numpy if that fails. Several networks can be loaded; their outputs are averaged.
 *
 * Every matrix is stored column by column, so a matrix-vector product is a sum of scaled
 * columns: plain loops the compiler vectorises without needing -ffast-math.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <malloc.h>
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

/* -DHALF_PRECISION keeps the GRU matrices that read hidden states as 16-bit floats (needs
 * F16C, FMA and AVX2): half the memory to stream through per row, which wins when the weights
 * do not fit the cache. Hidden states lie in [-1, 1], so the rounding (relative 2.4e-4 per
 * weight) stays harmless; the matrix that reads the features is always kept in full precision. */
#if defined(HALF_PRECISION) && defined(__F16C__) && defined(__FMA__) && defined(__AVX2__)
#include <immintrin.h>
typedef uint16_t weight;
#define HALF 1
#else
typedef float weight;
#define HALF 0
#endif

#define MAX_NETS 16
#define MAX_STAGES 8
#define MAX_LAYERS 8
#define MAX_TAPS 16

typedef struct {
    int out, width, taps, rows, newest;
    int offset[MAX_TAPS];        /* how many rows before the newest each tap reads */
    float *weight[MAX_TAPS];     /* per tap [width][out] */
    float *bias;                 /* [out] */
    float *ring;                 /* [rows][width]: the last `rows` inputs, circular */
    float *start;                /* [width]: what every row before a sequence counts as */
    float *result;               /* [out] */
} Stage;

typedef struct {
    int inputs, hidden;
    float *W_features;           /* layer 0: [inputs][3 hidden] */
    weight *W, *R;               /* later layers: [inputs][3 hidden]; every layer: [hidden][3 hidden] */
    float *bias_w, *bias_r;      /* [3 hidden] each */
    float *h, *gi, *gh;
} Layer;

typedef struct {
    int n, n_stages, n_layers;
    int slots, stride, heads, dim, row, filled;
    float *lo, *hi, *center, *scale;
    Stage stage[MAX_STAGES];
    Layer layer[MAX_LAYERS];
    float *input;                /* GRU input: scaled features, then the last convolution's output */
    float *Q, *K, *V;            /* [hidden + 1][dim]; last column is the bias */
    float *key_position, *value_position;      /* [heads][slots][dim / heads] */
    float *raw_keys, *raw_values;              /* [slots][dim], oldest first */
    float *keys, *values;                      /* the same with the position embeddings added */
    float *query, *read, *score;
    float *head;                 /* [2][hidden + 1 + dim]: top state, bias, attention read */
} Net;

typedef struct {
    int count;
    Net *net[MAX_NETS];
} Engine;

static float *floats(size_t count) {
    size_t bytes = ((count * sizeof(float) + 63) / 64 + 1) * 64;
    void *p;
#ifdef _WIN32
    p = _aligned_malloc(bytes, 64);
#else
    if (posix_memalign(&p, 64, bytes)) p = NULL;
#endif
    if (p) memset(p, 0, bytes);
    return (float *)p;
}

static float *copy_floats(const float **data, size_t count) {
    float *p = floats(count);
    if (p) memcpy(p, *data, count * sizeof(float));
    *data += count;
    return p;
}

/* y += A x, with A[j * rows + i] the entry in row i, column j. Eight columns per pass. */
static void add_product(const float *restrict A, const float *restrict x, float *restrict y, int rows, int cols) {
    int j = 0;
    for (; j + 8 <= cols; j += 8) {
        const float *restrict a0 = A + (size_t)j * rows;
        const float *restrict a1 = a0 + rows, *restrict a2 = a1 + rows, *restrict a3 = a2 + rows;
        const float *restrict a4 = a3 + rows, *restrict a5 = a4 + rows, *restrict a6 = a5 + rows;
        const float *restrict a7 = a6 + rows;
        const float x0 = x[j], x1 = x[j + 1], x2 = x[j + 2], x3 = x[j + 3];
        const float x4 = x[j + 4], x5 = x[j + 5], x6 = x[j + 6], x7 = x[j + 7];
        for (int i = 0; i < rows; i++)
            y[i] += (a0[i] * x0 + a1[i] * x1 + a2[i] * x2 + a3[i] * x3)
                  + (a4[i] * x4 + a5[i] * x5 + a6[i] * x6 + a7[i] * x7);
    }
    for (; j < cols; j++) {
        const float *restrict a = A + (size_t)j * rows;
        const float xj = x[j];
        for (int i = 0; i < rows; i++)
            y[i] += a[i] * xj;
    }
}

#if HALF
static weight *copy_weights(const float **data, size_t count) {
    weight *p = (weight *)floats(count);         /* more room than needed */
    if (p) for (size_t i = 0; i < count; i++) p[i] = _cvtss_sh((*data)[i], _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    *data += count;
    return p;
}

#define WIDEN(a) _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(a)))

/* add_product for a half-precision matrix. */
static void add_product_w(const weight *A, const float *x, float *y, int rows, int cols) {
    int j = 0;
    for (; j + 8 <= cols; j += 8) {
        const weight *a0 = A + (size_t)j * rows;
        const weight *a1 = a0 + rows, *a2 = a1 + rows, *a3 = a2 + rows;
        const weight *a4 = a3 + rows, *a5 = a4 + rows, *a6 = a5 + rows, *a7 = a6 + rows;
        const __m256 x0 = _mm256_set1_ps(x[j]), x1 = _mm256_set1_ps(x[j + 1]);
        const __m256 x2 = _mm256_set1_ps(x[j + 2]), x3 = _mm256_set1_ps(x[j + 3]);
        const __m256 x4 = _mm256_set1_ps(x[j + 4]), x5 = _mm256_set1_ps(x[j + 5]);
        const __m256 x6 = _mm256_set1_ps(x[j + 6]), x7 = _mm256_set1_ps(x[j + 7]);
        int i = 0;
        for (; i + 8 <= rows; i += 8) {
            __m256 s = _mm256_mul_ps(WIDEN(a0 + i), x0);
            __m256 t = _mm256_mul_ps(WIDEN(a4 + i), x4);
            s = _mm256_fmadd_ps(WIDEN(a1 + i), x1, s);
            t = _mm256_fmadd_ps(WIDEN(a5 + i), x5, t);
            s = _mm256_fmadd_ps(WIDEN(a2 + i), x2, s);
            t = _mm256_fmadd_ps(WIDEN(a6 + i), x6, t);
            s = _mm256_fmadd_ps(WIDEN(a3 + i), x3, s);
            t = _mm256_fmadd_ps(WIDEN(a7 + i), x7, t);
            _mm256_storeu_ps(y + i, _mm256_add_ps(_mm256_loadu_ps(y + i), _mm256_add_ps(s, t)));
        }
        for (; i < rows; i++)
            y[i] += (_cvtsh_ss(a0[i]) * x[j] + _cvtsh_ss(a1[i]) * x[j + 1] + _cvtsh_ss(a2[i]) * x[j + 2] + _cvtsh_ss(a3[i]) * x[j + 3])
                  + (_cvtsh_ss(a4[i]) * x[j + 4] + _cvtsh_ss(a5[i]) * x[j + 5] + _cvtsh_ss(a6[i]) * x[j + 6] + _cvtsh_ss(a7[i]) * x[j + 7]);
    }
    for (; j < cols; j++) {
        const weight *a = A + (size_t)j * rows;
        const __m256 xj = _mm256_set1_ps(x[j]);
        int i = 0;
        for (; i + 8 <= rows; i += 8)
            _mm256_storeu_ps(y + i, _mm256_fmadd_ps(WIDEN(a + i), xj, _mm256_loadu_ps(y + i)));
        for (; i < rows; i++)
            y[i] += _cvtsh_ss(a[i]) * x[j];
    }
}
#else
#define copy_weights copy_floats
#define add_product_w add_product
#endif

/* tanh as a ratio of two polynomials (the approximation used by Eigen); error below 4e-7. */
static inline float fast_tanh(float x) {
    x = x < -7.90531110763549805f ? -7.90531110763549805f : x;
    x = x > 7.90531110763549805f ? 7.90531110763549805f : x;
    const float x2 = x * x;
    float p = -2.76076847742355e-16f;
    p = p * x2 + 2.00018790482477e-13f;
    p = p * x2 + -8.60467152213735e-11f;
    p = p * x2 + 5.12229709037114e-08f;
    p = p * x2 + 1.48572235717979e-05f;
    p = p * x2 + 6.37261928875436e-04f;
    p = p * x2 + 4.89352455891786e-03f;
    float q = 1.19825839466702e-06f;
    q = q * x2 + 1.18534705686654e-04f;
    q = q * x2 + 2.26843463243900e-03f;
    q = q * x2 + 4.89352518554385e-03f;
    return p * x / q;
}

static void stage_output(const Stage *st, float *restrict out) {
    memcpy(out, st->bias, (size_t)st->out * sizeof(float));
    for (int t = 0; t < st->taps; t++) {
        int r = st->newest - st->offset[t];
        if (r < 0) r += st->rows;
        add_product(st->weight[t], st->ring + (size_t)r * st->width, out, st->out, st->width);
    }
    for (int i = 0; i < st->out; i++)
        out[i] = out[i] > 0.0f ? out[i] : 0.0f;
}

static void net_reset(Net *net) {
    for (int s = 0; s < net->n_stages; s++) {
        Stage *st = &net->stage[s];
        for (int r = 0; r < st->rows; r++)
            memcpy(st->ring + (size_t)r * st->width, st->start, (size_t)st->width * sizeof(float));
        st->newest = 0;
    }
    for (int l = 0; l < net->n_layers; l++)
        memset(net->layer[l].h, 0, (size_t)net->layer[l].hidden * sizeof(float));
    net->row = net->filled = 0;
}

static void attention_store(Net *net, const float *restrict h) {
    const int slots = net->slots, dim = net->dim, heads = net->heads, width = net->dim / net->heads;
    const int hidden = net->layer[net->n_layers - 1].hidden;
    const size_t kept = (size_t)(slots - 1) * dim * sizeof(float);
    float *restrict key = net->raw_keys + (size_t)(slots - 1) * dim;
    float *restrict value = net->raw_values + (size_t)(slots - 1) * dim;
    memmove(net->raw_keys, net->raw_keys + dim, kept);          /* the oldest entry drops out */
    memmove(net->raw_values, net->raw_values + dim, kept);
    memcpy(key, net->K + (size_t)hidden * dim, (size_t)dim * sizeof(float));
    add_product(net->K, h, key, dim, hidden);
    memcpy(value, net->V + (size_t)hidden * dim, (size_t)dim * sizeof(float));
    add_product(net->V, h, value, dim, hidden);
    if (net->filled < slots) net->filled++;
    for (int s = 0; s < slots; s++)
        for (int a = 0; a < heads; a++) {
            const float *kp = net->key_position + ((size_t)a * slots + s) * width;
            const float *vp = net->value_position + ((size_t)a * slots + s) * width;
            const size_t at = (size_t)s * dim + (size_t)a * width;
            for (int j = 0; j < width; j++) {
                net->keys[at + j] = net->raw_keys[at + j] + kp[j];
                net->values[at + j] = net->raw_values[at + j] + vp[j];
            }
        }
}

static void attention_read(Net *net, const float *restrict h) {
    const int slots = net->slots, dim = net->dim, heads = net->heads, width = net->dim / net->heads;
    const int hidden = net->layer[net->n_layers - 1].hidden;
    const int first = slots - net->filled;
    float *restrict query = net->query, *restrict read = net->read, *restrict score = net->score;
    memcpy(query, net->Q + (size_t)hidden * dim, (size_t)dim * sizeof(float));
    add_product(net->Q, h, query, dim, hidden);
    for (int a = 0; a < heads; a++) {
        const float *restrict q = query + a * width;
        float *restrict out = read + a * width;
        float peak = 0.0f;                           /* the always-present empty entry scores 0 */
        for (int s = first; s < slots; s++) {
            const float *restrict key = net->keys + (size_t)s * dim + a * width;
            float sum = 0.0f;
            for (int j = 0; j < width; j++) sum += q[j] * key[j];
            score[s] = sum;
            if (sum > peak) peak = sum;
        }
        float total = expf(-peak);
        for (int j = 0; j < width; j++) out[j] = 0.0f;
        for (int s = first; s < slots; s++) {
            const float *restrict value = net->values + (size_t)s * dim + a * width;
            const float weight_s = expf(score[s] - peak);
            total += weight_s;
            for (int j = 0; j < width; j++) out[j] += weight_s * value[j];
        }
        const float scale = 1.0f / total;
        for (int j = 0; j < width; j++) out[j] *= scale;
    }
}

static void net_step(Net *net, const float *restrict features, float *restrict out) {
    const int n = net->n;
    float *restrict x = net->input;
    for (int i = 0; i < n; i++) {                /* clamp, then map [lo, hi] to [-1, 1] */
        float v = features[i];
        v = v < net->lo[i] ? net->lo[i] : v;
        v = v > net->hi[i] ? net->hi[i] : v;
        x[i] = (v - net->center[i]) * net->scale[i];
    }

    const float *below = x;
    for (int s = 0; s < net->n_stages; s++) {
        Stage *st = &net->stage[s];
        if (++st->newest == st->rows) st->newest = 0;
        memcpy(st->ring + (size_t)st->newest * st->width, below, (size_t)st->width * sizeof(float));
        float *result = s + 1 < net->n_stages ? st->result : x + n;
        stage_output(st, result);
        below = result;
    }

    const float *restrict in = x;
    for (int l = 0; l < net->n_layers; l++) {
        Layer *layer = &net->layer[l];
        const int H = layer->hidden, H3 = 3 * layer->hidden, I = layer->inputs;
        float *restrict gi = layer->gi, *restrict gh = layer->gh, *restrict h = layer->h;
        memcpy(gi, layer->bias_w, (size_t)H3 * sizeof(float));
        if (l == 0) add_product(layer->W_features, in, gi, H3, I);     /* W_ih x + b_ih */
        else add_product_w(layer->W, in, gi, H3, I);
        memcpy(gh, layer->bias_r, (size_t)H3 * sizeof(float));
        add_product_w(layer->R, h, gh, H3, H);                   /* W_hh h + b_hh */
        for (int i = 0; i < 2 * H; i++)                          /* r and z; their rows are pre-halved */
            gi[i] = 0.5f * fast_tanh(gi[i] + gh[i]) + 0.5f;
        for (int i = 0; i < H; i++) {
            const float cand = fast_tanh(gi[2 * H + i] + gi[i] * gh[2 * H + i]);
            h[i] = cand + gi[H + i] * (h[i] - cand);
        }
        in = h;
    }

    const int H = net->layer[net->n_layers - 1].hidden;
    const float *restrict top = net->layer[net->n_layers - 1].h;
    if (net->slots) attention_read(net, top);
    const int total = H + 1 + net->dim;
    for (int t = 0; t < 2; t++) {
        const float *restrict w = net->head + (size_t)t * total;
        float sum = w[H];
        for (int i = 0; i < H; i++) sum += w[i] * top[i];
        for (int i = 0; i < net->dim; i++) sum += w[H + 1 + i] * net->read[i];
        out[t] = sum;
    }
    if (net->slots && ++net->row % net->stride == 0)             /* stored after the output: a row never reads itself */
        attention_store(net, top);
}

EXPORT int engine_half(void) {
    return HALF;
}

/* Runs every vectorised kernel once. solution.py calls it in a separate process first, so a
 * build that uses instructions this CPU lacks fails there and not in the scoring run. */
EXPORT int engine_selftest(void) {
    enum { ROWS = 48, COLS = 19 };
    float matrix[ROWS * COLS], x[COLS], y[ROWS], z[ROWS];
    const float *source = matrix;
    for (int i = 0; i < ROWS * COLS; i++) matrix[i] = (float)((i * 37) % 101 - 50) / 64.0f;
    for (int j = 0; j < COLS; j++) x[j] = (float)(j - 9) / 16.0f;
    memset(y, 0, sizeof y);
    memset(z, 0, sizeof z);
    weight *stored = copy_weights(&source, ROWS * COLS);
    if (!stored) return 2;
    add_product(matrix, x, y, ROWS, COLS);
    add_product_w(stored, x, z, ROWS, COLS);
    float worst = 0.0f, total = 0.0f;
    for (int i = 0; i < ROWS; i++) {
        const float gap = fabsf(y[i] - z[i]);
        if (gap > worst) worst = gap;
        total += fast_tanh(y[i]) + expf(-fabsf(z[i]));
    }
    return worst < 1e-2f && total == total ? 0 : 1;
}

EXPORT void *engine_create(void) {
    return calloc(1, sizeof(Engine));
}

/* meta: n, stages, layers, slots, stride, heads, dim; per stage: out, width, taps, rows, offsets;
 * per layer: inputs, hidden. data: the arrays in the order they are read below. Returns 0 if loaded. */
EXPORT int engine_add(void *handle, const int32_t *meta, const float *data) {
    Engine *engine = (Engine *)handle;
    if (engine->count >= MAX_NETS) return 1;
    Net *net = (Net *)calloc(1, sizeof(Net));
    if (!net) return 2;
    net->n = *meta++; net->n_stages = *meta++; net->n_layers = *meta++;
    net->slots = *meta++; net->stride = *meta++; net->heads = *meta++; net->dim = *meta++;
    if (net->n_stages > MAX_STAGES || net->n_layers > MAX_LAYERS || net->n_layers < 1) return 3;
    const int n = net->n;
    net->lo = copy_floats(&data, n);
    net->hi = copy_floats(&data, n);
    net->center = copy_floats(&data, n);
    net->scale = copy_floats(&data, n);

    int local = 0;
    for (int s = 0; s < net->n_stages; s++) {
        Stage *st = &net->stage[s];
        st->out = *meta++; st->width = *meta++; st->taps = *meta++; st->rows = *meta++;
        if (st->taps > MAX_TAPS) return 4;
        for (int t = 0; t < st->taps; t++) st->offset[t] = *meta++;
        st->start = floats(st->width);           /* stage 0: the feature means, which are 0 once scaled */
        if (s > 0) {                             /* later stages: the previous stage's output on its start rows */
            Stage *before = &net->stage[s - 1];
            for (int r = 0; r < before->rows; r++)
                memcpy(before->ring + (size_t)r * before->width, before->start, (size_t)before->width * sizeof(float));
            stage_output(before, st->start);
        }
        for (int t = 0; t < st->taps; t++) st->weight[t] = copy_floats(&data, (size_t)st->width * st->out);
        st->bias = copy_floats(&data, st->out);
        st->ring = floats((size_t)st->rows * st->width);
        st->result = floats(st->out);
        local = st->out;
    }
    net->input = floats(n + local);

    for (int l = 0; l < net->n_layers; l++) {
        Layer *layer = &net->layer[l];
        layer->inputs = *meta++; layer->hidden = *meta++;
        const size_t H3 = 3 * (size_t)layer->hidden;
        if (l == 0) layer->W_features = copy_floats(&data, layer->inputs * H3);
        else layer->W = copy_weights(&data, layer->inputs * H3);
        layer->bias_w = copy_floats(&data, H3);
        layer->R = copy_weights(&data, layer->hidden * H3);
        layer->bias_r = copy_floats(&data, H3);
        layer->h = floats(layer->hidden);
        layer->gi = floats(H3);
        layer->gh = floats(H3);
    }

    const int H = net->layer[net->n_layers - 1].hidden;
    if (net->slots) {
        const size_t dim = net->dim, entries = (size_t)net->slots * net->dim;
        net->Q = copy_floats(&data, (H + 1) * dim);
        net->K = copy_floats(&data, (H + 1) * dim);
        net->V = copy_floats(&data, (H + 1) * dim);
        net->key_position = copy_floats(&data, entries);
        net->value_position = copy_floats(&data, entries);
        net->raw_keys = floats(entries); net->raw_values = floats(entries);
        net->keys = floats(entries); net->values = floats(entries);
        net->query = floats(dim); net->score = floats(net->slots);
    }
    net->read = floats(net->dim + 1);
    net->head = copy_floats(&data, 2 * (size_t)(H + 1 + net->dim));
    net_reset(net);
    engine->net[engine->count++] = net;
    return 0;
}

EXPORT void engine_reset(void *handle) {
    Engine *engine = (Engine *)handle;
    for (int k = 0; k < engine->count; k++) net_reset(engine->net[k]);
}

/* Advance every network by one row; out[0..1] is the mean of their [t0, t1]. */
EXPORT void engine_step(void *handle, const float *features, float *out) {
    Engine *engine = (Engine *)handle;
    float sum0 = 0.0f, sum1 = 0.0f, one[2];
    for (int k = 0; k < engine->count; k++) {
        net_step(engine->net[k], features, one);
        sum0 += one[0]; sum1 += one[1];
    }
    out[0] = sum0 / (float)engine->count;
    out[1] = sum1 / (float)engine->count;
}
