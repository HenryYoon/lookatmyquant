// Raw records stay in the host cache. Offsets are supplied by the bundle.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

struct Job {
    const uint8_t *base, *res;
    float weight, gate_cap, up_cap;
};

namespace {
constexpr int H = 2304, D = 1152, B = 72;

inline float scale(const uint8_t *record, int offset, int row) {
    _Float16 value;
    std::memcpy(&value, record + offset + 2 * row, 2);
    return static_cast<float>(value);
}

// Traverse four rows together. The 16 input columns serve all four rows.
// Shift in the previous word's context, restarting both paths at each row.
template<int N, bool Expanded>
inline void project4(const Job &job, const int *off, int row,
                     const float *xb, const float *xr,
                     const float *base_lut, const float *res_lut, float *out) {
    constexpr int chunks = N / 16;
    const uint8_t *base = job.base + off[0] + row * chunks;
    const uint8_t *res = Expanded ? job.res + off[2] + row * (N / 4) : nullptr;
    float acc[4] = {}, delta[4] = {};
    unsigned b[4] = {};
    uint64_t r[4] = {};
    for (int i = 0; i < chunks; ++i) {
        const int w = chunks - 1 - i;
        const int col = 16 * i;
        #pragma GCC unroll 4
        for (int j = 0; j < 4; ++j) {
            const int pos = w + j * chunks;
            b[j] = (b[j] << 8) | base[pos];
            if (Expanded) {
                uint32_t word;
                std::memcpy(&word, res + pos * 4, 4);
                r[j] = (r[j] << 32) | word;
            }
            float a = 0, d = 0;
            #pragma omp simd reduction(+:a,d)
            for (int p = 0; p < 8; ++p) {
                const int x = col + 2 * p;
                const int s = 2 * ((b[j] >> (7 - p)) & 1023);
                a += base_lut[s] * xb[x] + base_lut[s + 1] * xb[x + 1];
                if (Expanded) {
                    // Preserve adjacent-pair accumulation with two scalar lookups.
                    const int shift = 30 - 4 * p;
                    d += res_lut[(r[j] >> shift) & 4095] * xr[x]
                       + res_lut[(r[j] >> (shift - 2)) & 4095] * xr[x + 1];
                }
            }
            acc[j] += a;
            delta[j] += d;
        }
    }
    for (int j = 0; j < 4; ++j) {
        float y = acc[j] * scale(job.base, off[1], row + j);
        if (Expanded) y += delta[j] * scale(job.res, off[3], row + j);
        out[row + j] = y;
    }
}

struct alignas(64) Work {
    float gu[2 * D], z[2][D], rotated[2][D], dn[H];
};
}  // namespace

extern "C" void stacked_cpu_experts_forward(
    const float *xb, const float *xr, const float *sign_b, const float *sign_r,
    const float *paley, const Job *jobs, int count, const int *offsets,
    const float *base_lut, const float *res_lut, float *out, int threads) {
    // Resolve the caller's TLS pointer before entering the team. All workers
    // must see the same scratch, including after the butterfly barrier.
    static thread_local std::vector<Work> storage;
    if (storage.size() < static_cast<size_t>(count)) storage.resize(count);
    Work *scratch = storage.data();
    #pragma omp parallel num_threads(threads)
    {
        #pragma omp for collapse(2) schedule(static, 8)
        for (int j = 0; j < count; ++j) {
            for (int i = 0; i < 2 * D; i += 4) {
                const Job &job = jobs[j];
                float *y = scratch[j].gu;
                if (job.res) project4<H, true>(job, offsets, i, xb, xr, base_lut, res_lut, y);
                else project4<H, false>(job, offsets, i, xb, nullptr, base_lut, res_lut, y);
            }
        }
        // One independent length-16 butterfly per Paley column.
        #pragma omp for collapse(2) schedule(static)
        for (int j = 0; j < count; ++j) {
            for (int c = 0; c < B; ++c) {
                const Job &job = jobs[j];
                Work &w = scratch[j];
                for (int h = 0; h < 16; ++h) {
                    const int i = h * B + c;
                    const float g = w.gu[i], u = w.gu[D + i];
                    const float v = std::tanh(g / job.gate_cap) * job.gate_cap
                        / (1.f + std::exp(-g)) * std::tanh(u / job.up_cap) * job.up_cap;
                    w.z[0][i] = v * sign_b[i];
                    if (job.res) w.z[1][i] = v * sign_r[i];
                }
                for (int s = 0; s < 1 + (job.res != nullptr); ++s) {
                    for (int stride = 1; stride < 16; stride *= 2) {
                        for (int h = 0; h < 16; ++h) {
                            if (h & stride) continue;
                            const int i = h * B + c, k = i + stride * B;
                            const float a = w.z[s][i], b = w.z[s][k];
                            w.z[s][i] = a + b;
                            w.z[s][k] = a - b;
                        }
                    }
                }
            }
        }
        #pragma omp for collapse(2) schedule(static)
        for (int j = 0; j < count; ++j) {
            for (int i = 0; i < D; ++i) {
                Work &w = scratch[j];
                for (int s = 0; s < 1 + (jobs[j].res != nullptr); ++s) {
                    float value = 0;
                    #pragma omp simd reduction(+:value)
                    for (int k = 0; k < B; ++k)
                        value += w.z[s][(i / B) * B + k] * paley[(i % B) * B + k];
                    w.rotated[s][i] = value * (1.f / std::sqrt(float(D)));
                }
            }
        }
        #pragma omp for collapse(2) schedule(static, 8)
        for (int j = 0; j < count; ++j) {
            for (int i = 0; i < H; i += 4) {
                const Job &job = jobs[j];
                Work &w = scratch[j];
                if (job.res) project4<D, true>(job, offsets+4, i, w.rotated[0], w.rotated[1], base_lut, res_lut, w.dn);
                else project4<D, false>(job, offsets+4, i, w.rotated[0], nullptr, base_lut, res_lut, w.dn);
            }
        }
        #pragma omp for
        for (int i = 0; i < H; ++i) {
            float sum = 0;
            for (int j = 0; j < count; ++j) sum += scratch[j].dn[i] * jobs[j].weight;
            out[i] = sum;
        }
    }
}
