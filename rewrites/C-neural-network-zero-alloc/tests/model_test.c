#include "matrix.h"
#include "layer.h"
#include "activation.h"
#include "model.h"
#include <time.h>
#include <stdlib.h>

int main(void) {
    srand(time(NULL));
    printf("input matrix:\n");
    matrix a = create_mat(3, 1);
    input_mat(a);
    print_mat(a);
    printf("\n");

    NeuralNetwork *nn = create_neural_network();
    add_layer(nn, create_dense_layer(3, 4, ACTIVATION_SIGMOID));
    add_layer(nn, create_dense_layer(4, 4, ACTIVATION_SIGMOID));
    add_layer(nn, create_dense_layer(4, 4, ACTIVATION_SIGMOID));
    matrix const *final_output = forward_network(a, nn);
    print_mat(*final_output);
    free_neural_network(nn);
    free_mat(&a);
    return 0;
}
