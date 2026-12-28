#include "matrix.h"
#include "layer.h"
#include "activation.h"
#include "model.h"
#include "trainer.h"
#include "dataset.h"
#include "dataloader.h"
#include <time.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>

int main(void) {
    srand(time(NULL));

    Dataset *ds = create_dataset(1, 1);
    matrix input = create_mat(1, 1);
    matrix output = create_mat(1, 1);
    for (int x = 1; x <= 20; x++) {
        input.data[0] = (float)x;
        output.data[0] = (float)(x * x);
        add_example(ds, input, output);
    }
    free_mat(&input);
    free_mat(&output);

    printf("DEBUG trainer_test: ds->num_examples=%d\n", ds->num_examples);
    printf("DEBUG trainer_test: ds->inputs[0] rows=%d cols=%d val=%f\n",
           ds->inputs[0].rows, ds->inputs[0].cols, mat_at(ds->inputs[0], 0, 0));

    NeuralNetwork *nn = create_neural_network();
    add_layer(nn, create_dense_layer(1, 8, ACTIVATION_SIGMOID));
    add_layer(nn, create_dense_layer(8, 8, ACTIVATION_SIGMOID));
    add_layer(nn, create_dense_layer(8, 1, ACTIVATION_SIGMOID));

    TrainedModel *model = create_trained_model(nn);
    normalize_dataset(ds, model);

    DataLoader *dl = create_dataloader(ds, 4);
    train(model, dl, 10000, 0.1f, LOSS_MSE);
    save_model(model, "model.bin");

    printf("\nTesting predictions:\n");
    matrix test_input = create_mat(1, 1);
    matrix predicted = create_mat(1, 1);
    for (int x = 21; x <= 30; x++) {
        test_input.data[0] = (float)x;
        predict_into(model, test_input, predicted);
        float expected = (float)(x * x);
        float pred_val = predicted.data[0];
        printf("x=%d: predicted=%.2f expected=%.2f error=%.2f%%\n",
               x, pred_val, expected, fabsf(pred_val - expected) / expected * 100.0f);
    }
    test_input.data[0] = 17.543f;
    predict_into(model, test_input, predicted);
    printf("predicted output : %f", predicted.data[0]);

    free_mat(&test_input);
    free_mat(&predicted);
    free_dataloader(dl);
    free_dataset(ds);
    free_trained_model(model);
    return 0;
}
