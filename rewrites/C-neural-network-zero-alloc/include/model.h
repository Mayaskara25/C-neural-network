#ifndef MODEL_H
#define MODEL_H

#include "matrix.h"
#include "layer.h"

#define INIT_CAPACITY 2

typedef struct {
    DenseLayer **layer;
    int num_of_layers;
    int capacity;
} NeuralNetwork;

NeuralNetwork* create_neural_network(void);
void add_layer(NeuralNetwork *network, DenseLayer *layer);
matrix const* forward_network(matrix input, NeuralNetwork *network);
void backward_network(matrix loss_grad, NeuralNetwork *network);
void backward_and_accumulate_network(matrix loss_grad, NeuralNetwork *network);
void update_weights(NeuralNetwork *network, float learning_rate);

void zero_network_accumulators(NeuralNetwork *nn);
void accumulate_network_gradients(NeuralNetwork *nn);
void update_weights_batch(NeuralNetwork *nn, float lr, int batch_size);

void free_neural_network(NeuralNetwork *network);

#endif
