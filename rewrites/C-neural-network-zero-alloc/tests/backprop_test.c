#include "loss.h"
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
    printf("output matrix:\n");
    matrix o = create_mat(4, 1);
    input_mat(o);

    NeuralNetwork *nn = create_neural_network();
    add_layer(nn, create_dense_layer(3, 4, ACTIVATION_SIGMOID));
    add_layer(nn, create_dense_layer(4, 4, ACTIVATION_SIGMOID));
    add_layer(nn, create_dense_layer(4, 4, ACTIVATION_SIGMOID));
    add_layer(nn, create_dense_layer(4, 4, ACTIVATION_LINEAR));

    matrix loss_grad = create_mat(4, 1);
    matrix final_out = create_mat(4, 1);

    for (int i = 0; i < 10000; i++) {
        matrix const *output = forward_network(a, nn);
        float loss = mse_direct(*output, o);
        if (i % 1000 == 0) {
            printf("loss at round %d:%f\n", i + 1, loss);
        }
        if (i == 9999) {
            copy_into(*output, final_out);
        }
        mse_derivative_into(*output, o, loss_grad);
        backward_network(loss_grad, nn);
        update_weights(nn, 0.1f);
        if (i == 9999) {
            print_mat(final_out);
        }
    }
    free_mat(&loss_grad);
    free_mat(&final_out);
    free_neural_network(nn);
    free_mat(&a);
    free_mat(&o);
    return 0;
}
