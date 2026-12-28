#ifndef ACTIVATION_H
#define ACTIVATION_H

#include <math.h>

typedef enum {
    ACTIVATION_SIGMOID = 0,
    ACTIVATION_RELU = 1,
    ACTIVATION_TANH = 2,
    ACTIVATION_LINEAR = 3,
    ACTIVATION_LEAKY_RELU = 4
} ActivationID;

float no_activation(float a);
float no_activ_derivative(float a);
float sigmoid_activation(float a);
float sigmoid_derivative(float a);
float relu_activation(float a);
float relu_derivative(float a);
float leaky_relu_activation(float a);
float leaky_relu_derivative(float a);
float tanh_activation(float a);
float tanh_derivative(float a);

static inline float apply_activation(ActivationID id, float a) {
    switch (id) {
        case ACTIVATION_SIGMOID:
            return 1.0f / (1.0f + expf(-a));
        case ACTIVATION_RELU:
            return a > 0.0f ? a : 0.0f;
        case ACTIVATION_TANH: {
            float ep = expf(a);
            float em = expf(-a);
            return (ep - em) / (ep + em);
        }
        case ACTIVATION_LINEAR:
            return a;
        case ACTIVATION_LEAKY_RELU:
            return a > 0.0f ? a : 0.01f * a;
        default:
            return a;
    }
}

static inline float apply_derivative(ActivationID id, float a) {
    switch (id) {
        case ACTIVATION_SIGMOID: {
            float e = expf(-a);
            float denom = 1.0f + e;
            return e / (denom * denom);
        }
        case ACTIVATION_RELU:
            return a > 0.0f ? 1.0f : 0.0f;
        case ACTIVATION_TANH: {
            float sum = expf(a) + expf(-a);
            return 4.0f / (sum * sum);
        }
        case ACTIVATION_LINEAR:
            return 1.0f;
        case ACTIVATION_LEAKY_RELU:
            return a > 0.0f ? 1.0f : 0.01f;
        default:
            return 1.0f;
    }
}

#endif
