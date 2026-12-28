#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "activation.h"
#include "matrix.h"
#include "layer.h"

DenseLayer* create_dense_layer(int input_size, int output_size, ActivationID activation) {
    DenseLayer *d = (DenseLayer*)malloc(sizeof(DenseLayer));
    if (d == NULL) {
        fprintf(stderr, "Error : layer malloc failed");
        return NULL;
    }
    d->in_size = input_size;
    d->out_size = output_size;
    d->weights = create_mat(output_size, input_size);
    d->bias = create_mat(output_size, 1);
    d->input = create_mat(input_size, 1);
    d->output = create_mat(output_size, 1);
    d->z = create_mat(output_size, 1);
    d->delta = create_mat(output_size, 1);
    d->dW = create_mat(output_size, input_size);
    d->db = create_mat(output_size, 1);
    d->dx = create_mat(input_size, 1);
    d->accumulated_dW = create_mat(output_size, input_size);
    d->accumulated_db = create_mat(output_size, 1);
    d->activation = activation;

    if (activation == ACTIVATION_RELU) {
        he_init_mat(d->weights, input_size);
    } else {
        xavier_init_mat(d->weights, input_size);
    }
    zero_mat(d->bias);
    return d;
}

void forward_pass(matrix input, DenseLayer *layer) {
    int in_n = layer->in_size;
    int out_n = layer->out_size;
    ActivationID act = layer->activation;
    float *restrict inp = layer->input.data;
    const float *restrict src = input.data;
    const float *restrict w = layer->weights.data;
    const float *restrict b = layer->bias.data;
    float *restrict z = layer->z.data;
    float *restrict out = layer->output.data;

    for (int c = 0; c < in_n; c++) {
        inp[c] = src[c];
    }

    for (int r = 0; r < out_n; r++) {
        int row = r * in_n;
        float sum = b[r];
        for (int c = 0; c < in_n; c++) {
            sum += w[row + c] * inp[c];
        }
        z[r] = sum;
        out[r] = apply_activation(act, sum);
    }
}

void backward_pass(matrix upstream_gradient, DenseLayer *layer) {
    int in_n = layer->in_size;
    int out_n = layer->out_size;
    ActivationID act = layer->activation;
    const float *restrict up = upstream_gradient.data;
    const float *restrict z = layer->z.data;
    const float *restrict inp = layer->input.data;
    const float *restrict w = layer->weights.data;
    float *restrict delta = layer->delta.data;
    float *restrict db = layer->db.data;
    float *restrict dW = layer->dW.data;
    float *restrict dx = layer->dx.data;

    for (int c = 0; c < in_n; c++) {
        dx[c] = 0.0f;
    }

    for (int r = 0; r < out_n; r++) {
        float d = up[r] * apply_derivative(act, z[r]);
        delta[r] = d;
        db[r] = d;
        int row = r * in_n;
        for (int c = 0; c < in_n; c++) {
            dW[row + c] = d * inp[c];
            dx[c] += w[row + c] * d;
        }
    }
}

void backward_and_accumulate(matrix upstream_gradient, DenseLayer *layer, int compute_dx) {
    int in_n = layer->in_size;
    int out_n = layer->out_size;
    ActivationID act = layer->activation;
    const float *restrict up = upstream_gradient.data;
    const float *restrict z = layer->z.data;
    const float *restrict inp = layer->input.data;
    const float *restrict w = layer->weights.data;
    float *restrict acc_db = layer->accumulated_db.data;
    float *restrict acc_dW = layer->accumulated_dW.data;
    float *restrict dx = layer->dx.data;

    if (compute_dx) {
        for (int c = 0; c < in_n; c++) {
            dx[c] = 0.0f;
        }
    }

    for (int r = 0; r < out_n; r++) {
        float d = up[r] * apply_derivative(act, z[r]);
        acc_db[r] += d;
        int row = r * in_n;
        if (compute_dx) {
            for (int c = 0; c < in_n; c++) {
                acc_dW[row + c] += d * inp[c];
                dx[c] += w[row + c] * d;
            }
        } else {
            for (int c = 0; c < in_n; c++) {
                acc_dW[row + c] += d * inp[c];
            }
        }
    }
}

void zero_accumulators(DenseLayer *layer) {
    zero_mat(layer->accumulated_db);
    zero_mat(layer->accumulated_dW);
}

void accumulate_gradients(DenseLayer *layer) {
    int w_len = layer->dW.rows * layer->dW.cols;
    for (int i = 0; i < w_len; i++) {
        layer->accumulated_dW.data[i] += layer->dW.data[i];
    }
    int b_len = layer->db.rows;
    for (int i = 0; i < b_len; i++) {
        layer->accumulated_db.data[i] += layer->db.data[i];
    }
}

void free_dense_layer(DenseLayer *layer) {
    free_mat(&layer->weights);
    free_mat(&layer->bias);
    free_mat(&layer->input);
    free_mat(&layer->output);
    free_mat(&layer->z);
    free_mat(&layer->dW);
    free_mat(&layer->db);
    free_mat(&layer->dx);
    free_mat(&layer->delta);
    free_mat(&layer->accumulated_db);
    free_mat(&layer->accumulated_dW);
    free(layer);
}
