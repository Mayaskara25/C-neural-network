#include "layer.h"
#include "matrix.h"
#include "model.h"
#include <stdio.h>
#include <stdlib.h>

NeuralNetwork* create_neural_network(void) {
    NeuralNetwork *nn = (NeuralNetwork*)malloc(sizeof(NeuralNetwork));
    nn->layer = NULL;
    nn->num_of_layers = 0;
    nn->capacity = INIT_CAPACITY;
    return nn;
}

void add_layer(NeuralNetwork *network, DenseLayer *layer) {
    if (network->layer == NULL) {
        DenseLayer **temp1 = (DenseLayer**)malloc(INIT_CAPACITY * sizeof(DenseLayer*));
        if (temp1 != NULL) {
            network->layer = temp1;
        } else {
            fprintf(stderr, "ERROR : Couldnt add layer as first malloc failed ");
            return;
        }
    } else if (network->num_of_layers == network->capacity) {
        DenseLayer **temp = (DenseLayer**)realloc(network->layer, (network->capacity + 1) * sizeof(DenseLayer*));
        if (temp != NULL) {
            network->layer = temp;
            network->capacity++;
        } else {
            fprintf(stderr, "ERROR : couldnt add the layer as realloc failed");
            return;
        }
    }
    network->layer[network->num_of_layers] = layer;
    network->num_of_layers++;
}

matrix const* forward_network(matrix input, NeuralNetwork *network) {
    matrix current = input;
    for (int i = 0; i < network->num_of_layers; i++) {
        forward_pass(current, network->layer[i]);
        current = network->layer[i]->output;
    }
    return &network->layer[network->num_of_layers - 1]->output;
}

void backward_network(matrix loss_grad, NeuralNetwork *network) {
    matrix current_grad = loss_grad;
    for (int i = network->num_of_layers - 1; i >= 0; i--) {
        backward_pass(current_grad, network->layer[i]);
        current_grad = network->layer[i]->dx;
    }
}

void backward_and_accumulate_network(matrix loss_grad, NeuralNetwork *network) {
    matrix current_grad = loss_grad;
    for (int i = network->num_of_layers - 1; i >= 0; i--) {
        backward_and_accumulate(current_grad, network->layer[i], i > 0);
        current_grad = network->layer[i]->dx;
    }
}

void update_weights(NeuralNetwork *network, float learning_rate) {
    for (int i = 0; i < network->num_of_layers; i++) {
        DenseLayer *layer = network->layer[i];
        int w_len = layer->weights.rows * layer->weights.cols;
        float *restrict w = layer->weights.data;
        const float *restrict dW = layer->dW.data;
        for (int k = 0; k < w_len; k++) {
            w[k] -= learning_rate * dW[k];
        }
        int b_len = layer->bias.rows;
        float *restrict b = layer->bias.data;
        const float *restrict db = layer->db.data;
        for (int k = 0; k < b_len; k++) {
            b[k] -= learning_rate * db[k];
        }
    }
}

void zero_network_accumulators(NeuralNetwork *nn) {
    for (int i = 0; i < nn->num_of_layers; i++) {
        zero_accumulators(nn->layer[i]);
    }
}

void accumulate_network_gradients(NeuralNetwork *nn) {
    for (int i = 0; i < nn->num_of_layers; i++) {
        accumulate_gradients(nn->layer[i]);
    }
}

void update_weights_batch(NeuralNetwork *nn, float lr, int batch_size) {
    float scale = lr / (float)batch_size;
    for (int i = 0; i < nn->num_of_layers; i++) {
        DenseLayer *layer = nn->layer[i];
        int w_len = layer->weights.rows * layer->weights.cols;
        float *restrict w = layer->weights.data;
        const float *restrict acc_dW = layer->accumulated_dW.data;
        for (int k = 0; k < w_len; k++) {
            w[k] -= scale * acc_dW[k];
        }
        int b_len = layer->bias.rows;
        float *restrict b = layer->bias.data;
        const float *restrict acc_db = layer->accumulated_db.data;
        for (int k = 0; k < b_len; k++) {
            b[k] -= scale * acc_db[k];
        }
    }
}

void free_neural_network(NeuralNetwork *network) {
    for (int i = 0; i < network->num_of_layers; i++) {
        free_dense_layer(network->layer[i]);
    }
    free(network->layer);
    free(network);
}
