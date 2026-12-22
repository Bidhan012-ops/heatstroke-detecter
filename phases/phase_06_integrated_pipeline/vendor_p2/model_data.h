/*
 * HeatGuard AI — Auto-generated Edge Model Header (5-24-12-1, INT8 Quantized)
 * WARNING: Trained on a synthetically generated dataset. Do NOT use for medical decisions.
 * Feature order:
 *   body_temp_c, ambient_temp_c, temp_rise_rate_c_per_min, heart_rate_bpm, hr_delta_bpm
 * body_temp_c is already estimated core temperature; do NOT re-apply skin-to-core formula.
 * Raw quantized weights+biases size: 568 bytes (0.555 kB)
 * Estimated C payload incl. constants: 692 bytes (0.676 kB) (< 10 kB limit)
 * TFLite Micro tensor arena: UNVERIFIED (measure on ESP32 device with TFLM AllocateTensors())
 * Pure ANSI-C scratch buffer requirement (no TFLM runtime): 24 + 12 = 36 bytes (int8) + 144 bytes (int32 acc).
 */

#ifndef HEATGUARD_MODEL_DATA_H
#define HEATGUARD_MODEL_DATA_H

#include <math.h>
#include <stdint.h>

#define HG_INPUT_DIM 5
#define HG_HIDDEN1_DIM 24
#define HG_HIDDEN2_DIM 12
#define HG_OUTPUT_DIM 1
#define HG_QUANT_PAYLOAD_BYTES 568
#define HG_TFLM_ARENA_LIMIT_BYTES 20480
#define HG_MODEL_SIZE_LIMIT_BYTES 10240
#define HG_TFLM_ARENA_STATUS "UNVERIFIED_MEASURE_ON_DEVICE"

/* Training-fold-only StandardScaler constants (fit on dev users only) */
static const float HG_SCALER_MEAN[5] = {
    37.93999686f, 34.25547193f, 0.05782032f, 109.18805268f, 41.69103167f
};
static const float HG_SCALER_STD[5] = {
    1.33386114f, 6.27592799f, 0.06364636f, 30.00704064f, 29.58705691f
};
static const float HG_TRAIN_MEDIANS[5] = {
    37.62000000f, 33.95000000f, 0.03800000f, 106.20000000f, 38.30000000f
};

/* Quantization parameters calibrated on representative dev-user dataset ONLY */
static const float HG_IN_SCALE = 0.0223144750f;
static const int32_t HG_IN_ZP = -36;
static const float HG_A1_SCALE = 0.0223225623f;
static const int32_t HG_A1_ZP = -128;
static const float HG_A2_SCALE = 0.0300506755f;
static const int32_t HG_A2_ZP = -128;
static const float HG_LOGIT_SCALE = 0.1099327810f;
static const int32_t HG_LOGIT_ZP = -25;

static const float HG_W1_SCALE = 0.0083060422f;
static const float HG_W2_SCALE = 0.0052205767f;
static const float HG_W3_SCALE = 0.0078388034f;

/* Row-major INT8 weights and INT32 biases */
static const int8_t HG_W1_Q[120] = {
    116, 0, -79, -47, -41, 28, 0, 0, 0, 0, -43, 0,
    -17, 0, 127, 0, 0, 3, 0, 0, 0, 0, 0, -47,
    45, 0, -38, -25, -23, 15, 0, 0, 0, 0, -23, 0,
    -11, 0, 52, 0, 0, 2, 0, 0, 0, 0, 0, -25,
    44, 0, -19, -13, -12, 6, 0, 0, 0, 0, -12, 0,
    -4, 0, 48, 0, 0, 1, 0, 0, 0, 0, 0, -12,
    30, 0, -23, -20, -20, 16, 0, 0, 0, 0, -19, 0,
    -11, 0, 33, 0, 0, 2, 0, 0, 0, 0, 0, -20,
    40, 0, -29, -20, -20, 14, 0, 0, 0, 0, -19, 0,
    -11, 0, 44, 0, 0, 2, 0, 0, 0, 0, 0, -20
};
static const int32_t HG_B1_Q[24] = {
    -269, -189, 4985, 3362, 2924, -772, -106, 0,
    -143, 0, 3159, -493, 1245, 0, -346, -322,
    -618, -142, -257, -240, 0, -352, 0, 3329
};
static const int8_t HG_W2_Q[288] = {
    -61, 70, -66, 74, -45, -60, -50, -65, 75, -28, 0, 115,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    52, -40, 58, -40, 35, 54, 39, 57, -42, 19, 0, -59,
    31, -23, 34, -23, 21, 32, 23, 34, -24, 12, 0, -33,
    26, -20, 29, -20, 18, 28, 20, 29, -21, 10, 0, -28,
    -16, 17, -17, 18, -12, -16, -13, -17, 18, -8, 0, 28,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    28, -21, 31, -21, 19, 29, 21, 31, -22, 11, 0, -30,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    10, -8, 12, -7, 7, 11, 8, 11, -8, 4, 0, -10,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    -67, 77, -73, 82, -49, -66, -55, -72, 83, -31, 0, 127,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    -1, 1, -2, 2, -1, -1, -1, -2, 2, -1, 0, 3,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    31, -23, 34, -23, 21, 32, 23, 33, -24, 12, 0, -33
};
static const int32_t HG_B2_Q[12] = {
    9904, 3968, 10576, 3557, 7365, 9213, 8203, 10530,
    4038, 4830, -1479, 5089
};
static const int8_t HG_W3_Q[12] = {
    -80, 77, -89, 81, -53, -83, -59, -87, 82, -29, 0, 127
};
static const int32_t HG_B3_Q[1] = {
    -950
};

/* Alert bands (patent Stage-1 thresholds; validate on real data before deployment) */
#define HG_ALERT_CAUTION_THRESHOLD 0.40f
#define HG_ALERT_EXHAUSTION_THRESHOLD 0.65f
#define HG_ALERT_STROKE_THRESHOLD 0.85f

static inline int8_t hg_quantize_i8(float x, float scale, int32_t zp) {
    int32_t q = (int32_t)lrintf(x / scale) + zp;
    if (q < -128) q = -128;
    if (q > 127) q = 127;
    return (int8_t)q;
}

/* Self-contained INT8 inference (matches Python QuantizedEdgeMLP exactly). */
static inline float heatguard_edge_predict_int8(const float raw_features[HG_INPUT_DIM]) {
    int32_t x_q[HG_INPUT_DIM];
    for (int i = 0; i < HG_INPUT_DIM; ++i) {
        float xs = (raw_features[i] - HG_SCALER_MEAN[i]) / HG_SCALER_STD[i];
        x_q[i] = (int32_t)hg_quantize_i8(xs, HG_IN_SCALE, HG_IN_ZP) - HG_IN_ZP;
    }
    int32_t a1_q[HG_HIDDEN1_DIM];
    const float s1 = HG_IN_SCALE * HG_W1_SCALE;
    for (int j = 0; j < HG_HIDDEN1_DIM; ++j) {
        int32_t acc = HG_B1_Q[j];
        for (int i = 0; i < HG_INPUT_DIM; ++i) acc += x_q[i] * (int32_t)HG_W1_Q[i * HG_HIDDEN1_DIM + j];
        float a = (float)acc * s1;
        if (a < 0.0f) a = 0.0f;
        a1_q[j] = (int32_t)hg_quantize_i8(a, HG_A1_SCALE, HG_A1_ZP) - HG_A1_ZP;
    }
    int32_t a2_q[HG_HIDDEN2_DIM];
    const float s2 = HG_A1_SCALE * HG_W2_SCALE;
    for (int j = 0; j < HG_HIDDEN2_DIM; ++j) {
        int32_t acc = HG_B2_Q[j];
        for (int i = 0; i < HG_HIDDEN1_DIM; ++i) acc += a1_q[i] * (int32_t)HG_W2_Q[i * HG_HIDDEN2_DIM + j];
        float a = (float)acc * s2;
        if (a < 0.0f) a = 0.0f;
        a2_q[j] = (int32_t)hg_quantize_i8(a, HG_A2_SCALE, HG_A2_ZP) - HG_A2_ZP;
    }
    int32_t acc3 = HG_B3_Q[0];
    for (int i = 0; i < HG_HIDDEN2_DIM; ++i) acc3 += a2_q[i] * (int32_t)HG_W3_Q[i];
    float z3 = (float)acc3 * (HG_A2_SCALE * HG_W3_SCALE);
    int8_t z3_q = hg_quantize_i8(z3, HG_LOGIT_SCALE, HG_LOGIT_ZP);
    float z3_dq = (float)((int32_t)z3_q - HG_LOGIT_ZP) * HG_LOGIT_SCALE;
    if (z3_dq < -50.0f) z3_dq = -50.0f;
    if (z3_dq > 50.0f) z3_dq = 50.0f;
    return 1.0f / (1.0f + expf(-z3_dq));
}

#endif /* HEATGUARD_MODEL_DATA_H */
