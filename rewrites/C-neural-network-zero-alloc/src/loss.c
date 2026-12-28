#include "matrix.h"
#include "loss.h"
#include <stdio.h>
#include <math.h>

float mse_direct(matrix y_predicted, matrix y_actual) {
    int n = y_actual.rows * y_actual.cols;
    float total = 0.0f;
    for (int i = 0; i < n; i++) {
        float d = y_actual.data[i] - y_predicted.data[i];
        total += d * d;
    }
    return total / (float)n;
}

float mse(matrix y_predicted, matrix y_actual) {
    if (y_actual.cols != y_predicted.cols || y_actual.rows != y_predicted.rows) {
        fprintf(stderr, "ERROR : Invlaid argument matrices for mse calculation");
        return 1.0f;
    }
    return mse_direct(y_predicted, y_actual);
}

void mse_derivative_into(matrix y_predicted, matrix y_actual, matrix out) {
    int n = y_actual.rows * y_actual.cols;
    float coeff = -2.0f / (float)n;
    for (int i = 0; i < n; i++) {
        out.data[i] = (y_actual.data[i] - y_predicted.data[i]) * coeff;
    }
}

matrix mse_derivative(matrix y_predicted, matrix y_actual) {
    if (y_actual.cols != y_predicted.cols || y_actual.rows != y_predicted.rows) {
        mat_error("ERROR : Invlaid argument matrices for mse calculation");
    }
    matrix ans = create_mat(y_actual.rows, y_actual.cols);
    mse_derivative_into(y_predicted, y_actual, ans);
    return ans;
}

float mae_direct(matrix y_predicted, matrix y_actual) {
    int n = y_actual.rows * y_actual.cols;
    float total = 0.0f;
    for (int i = 0; i < n; i++) {
        total += fabsf(y_predicted.data[i] - y_actual.data[i]);
    }
    return total / (float)n;
}

float mae(matrix y_predicted, matrix y_actual) {
    if (y_actual.cols != y_predicted.cols || y_actual.rows != y_predicted.rows) {
        fprintf(stderr, "ERROR : Invlaid argument matrices for mae calculation");
        return 1.0f;
    }
    return mae_direct(y_predicted, y_actual);
}

void mae_derivative_into(matrix y_predicted, matrix y_actual, matrix out) {
    int n = y_actual.rows * y_actual.cols;
    float inv_n = 1.0f / (float)n;
    for (int i = 0; i < n; i++) {
        float e = y_predicted.data[i] - y_actual.data[i];
        float sign = (e > 0.0f) ? 1.0f : (e < 0.0f ? -1.0f : 0.0f);
        out.data[i] = sign * inv_n;
    }
}

matrix mae_derivative(matrix y_predicted, matrix y_actual) {
    if (y_actual.cols != y_predicted.cols || y_actual.rows != y_predicted.rows) {
        mat_error("ERROR : Invlaid argument matrices for mae calculation");
    }
    matrix ans = create_mat(y_actual.rows, y_actual.cols);
    mae_derivative_into(y_predicted, y_actual, ans);
    return ans;
}

float huber_direct(matrix y_predicted, matrix y_actual) {
    const float delta = 1.0f;
    int n = y_actual.rows * y_actual.cols;
    float total = 0.0f;
    for (int i = 0; i < n; i++) {
        float e = y_predicted.data[i] - y_actual.data[i];
        float ae = fabsf(e);
        total += (ae <= delta) ? (0.5f * e * e) : (delta * (ae - 0.5f * delta));
    }
    return total / (float)n;
}

float huber(matrix y_predicted, matrix y_actual) {
    if (y_actual.cols != y_predicted.cols || y_actual.rows != y_predicted.rows) {
        fprintf(stderr, "ERROR : Invlaid argument matrices for huber calculation");
        return 1.0f;
    }
    return huber_direct(y_predicted, y_actual);
}

void huber_derivative_into(matrix y_predicted, matrix y_actual, matrix out) {
    const float delta = 1.0f;
    int n = y_actual.rows * y_actual.cols;
    float inv_n = 1.0f / (float)n;
    for (int i = 0; i < n; i++) {
        float e = y_predicted.data[i] - y_actual.data[i];
        if (fabsf(e) <= delta) {
            out.data[i] = e * inv_n;
        } else {
            float sign = (e > 0.0f) ? 1.0f : -1.0f;
            out.data[i] = delta * sign * inv_n;
        }
    }
}

matrix huber_derivative(matrix y_predicted, matrix y_actual) {
    if (y_actual.cols != y_predicted.cols || y_actual.rows != y_predicted.rows) {
        mat_error("ERROR : Invlaid argument matrices for huber calculation");
    }
    matrix ans = create_mat(y_actual.rows, y_actual.cols);
    huber_derivative_into(y_predicted, y_actual, ans);
    return ans;
}

float binary_cross_entropy(matrix y_predicted, matrix y_actual) {
    if (y_actual.cols != y_predicted.cols || y_actual.rows != y_predicted.rows) {
        fprintf(stderr, "ERROR : Invlaid argument matrices for binary_cross_entropy calculation");
        return 1.0f;
    }
    const float eps = 1e-7f;
    int n = y_actual.rows * y_actual.cols;
    float total = 0.0f;
    for (int i = 0; i < n; i++) {
        float p = y_predicted.data[i];
        if (p < eps) p = eps;
        if (p > 1.0f - eps) p = 1.0f - eps;
        float y = y_actual.data[i];
        total += -(y * logf(p) + (1.0f - y) * logf(1.0f - p));
    }
    return total / (float)n;
}

matrix binary_cross_entropy_derivative(matrix y_predicted, matrix y_actual) {
    if (y_actual.cols != y_predicted.cols || y_actual.rows != y_predicted.rows) {
        mat_error("ERROR : Invlaid argument matrices for binary_cross_entropy calculation");
    }
    const float eps = 1e-7f;
    int n = y_actual.rows * y_actual.cols;
    float inv_n = 1.0f / (float)n;
    matrix ans = create_mat(y_predicted.rows, y_predicted.cols);
    for (int i = 0; i < n; i++) {
        float p = y_predicted.data[i];
        if (p < eps) p = eps;
        if (p > 1.0f - eps) p = 1.0f - eps;
        float y = y_actual.data[i];
        ans.data[i] = ((p - y) / (p * (1.0f - p))) * inv_n;
    }
    return ans;
}

float eval_loss_direct(LossID id, matrix y_predicted, matrix y_actual) {
    switch (id) {
        case LOSS_MSE: return mse_direct(y_predicted, y_actual);
        case LOSS_MAE: return mae_direct(y_predicted, y_actual);
        case LOSS_HUBER: return huber_direct(y_predicted, y_actual);
        default: return mse_direct(y_predicted, y_actual);
    }
}

void eval_loss_derivative_into(LossID id, matrix y_predicted, matrix y_actual, matrix out) {
    switch (id) {
        case LOSS_MSE: mse_derivative_into(y_predicted, y_actual, out); break;
        case LOSS_MAE: mae_derivative_into(y_predicted, y_actual, out); break;
        case LOSS_HUBER: huber_derivative_into(y_predicted, y_actual, out); break;
        default: mse_derivative_into(y_predicted, y_actual, out); break;
    }
}
