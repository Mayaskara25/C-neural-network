#include <math.h>
#include "activation.h"

float no_activation(float a) { return a; }
float no_activ_derivative(float a) { (void)a; return 1.0f; }

float sigmoid_activation(float a) { return 1.0f / (1.0f + expf(-a)); }
float sigmoid_derivative(float a) {
    float e = expf(-a);
    float denom = 1.0f + e;
    return e / (denom * denom);
}

float relu_activation(float a) { return a > 0.0f ? a : 0.0f; }
float relu_derivative(float a) { return a > 0.0f ? 1.0f : 0.0f; }

float leaky_relu_activation(float a) { return a > 0.0f ? a : 0.01f * a; }
float leaky_relu_derivative(float a) { return a > 0.0f ? 1.0f : 0.01f; }

float tanh_activation(float a) {
    float ep = expf(a);
    float em = expf(-a);
    return (ep - em) / (ep + em);
}

float tanh_derivative(float a) {
    float sum = expf(a) + expf(-a);
    return 4.0f / (sum * sum);
}
