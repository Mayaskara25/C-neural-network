#ifndef LAYER_H
#define LAYER_H

#include "matrix.h"
#include "activation.h"

typedef struct {
    int in_size;
    int out_size;
    matrix weights;
    matrix bias;
    matrix output;
    matrix input;
    matrix z;
    matrix delta;
    matrix dW;
    matrix db;
    matrix dx;
    matrix accumulated_dW;
    matrix accumulated_db;
    ActivationID activation;
} DenseLayer;

DenseLayer* create_dense_layer(int input_size, int output_size, ActivationID activation);
void forward_pass(matrix input, DenseLayer *layer);
void backward_pass(matrix upstream_gradient, DenseLayer *layer);
void backward_and_accumulate(matrix upstream_gradient, DenseLayer *layer, int compute_dx);
void zero_accumulators(DenseLayer *layer);
void accumulate_gradients(DenseLayer *layer);
void free_dense_layer(DenseLayer *layer);

#endif
