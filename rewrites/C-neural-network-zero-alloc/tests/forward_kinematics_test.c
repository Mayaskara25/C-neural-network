#include "matrix.h"
#include "layer.h"
#include "activation.h"
#include "model.h"
#include "trainer.h"
#include "dataset.h"
#include "dataloader.h"
#include "csv.h"
#include <time.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>

int main(void) {
    srand(time(NULL));

    CSV *train_csv = read_csv("data/forward_kinematics/train.csv", 1);
    if (train_csv == NULL) {
        fprintf(stderr, "run scripts/generate_forward_kinematics.py first\n");
        return 1;
    }
    Dataset *train_ds = csv_to_dataset(train_csv, 2, 2);
    free_csv(train_csv);

    CSV *test_csv = read_csv("data/forward_kinematics/test.csv", 1);
    if (test_csv == NULL) {
        fprintf(stderr, "run scripts/generate_forward_kinematics.py first\n");
        free_dataset(train_ds);
        return 1;
    }
    Dataset *test_ds = csv_to_dataset(test_csv, 2, 2);
    free_csv(test_csv);

    printf("train examples: %d, test examples: %d\n", train_ds->num_examples, test_ds->num_examples);

    NeuralNetwork *nn = create_neural_network();
    add_layer(nn, create_dense_layer(2, 16, ACTIVATION_RELU));
    add_layer(nn, create_dense_layer(16, 16, ACTIVATION_RELU));
    add_layer(nn, create_dense_layer(16, 2, ACTIVATION_LINEAR));

    TrainedModel *model = create_trained_model(nn);
    normalize_dataset(train_ds, model);

    DataLoader *dl = create_dataloader(train_ds, 16);
    train(model, dl, 3000, 0.02f, LOSS_MSE);

    printf("\nTesting on held-out set:\n");
    matrix predicted = create_mat(2, 1);
    float total_x_error = 0.0f, total_y_error = 0.0f;
    for (int i = 0; i < test_ds->num_examples; i++) {
        predict_into(model, test_ds->inputs[i], predicted);
        float expected_x = test_ds->outputs[i].data[0];
        float expected_y = test_ds->outputs[i].data[1];
        float pred_x = predicted.data[0];
        float pred_y = predicted.data[1];
        float x_error = fabsf(pred_x - expected_x);
        float y_error = fabsf(pred_y - expected_y);
        total_x_error += x_error;
        total_y_error += y_error;

        if (i < 10) {
            printf("a1=%.2f a2=%.2f: predicted=(%.3f,%.3f) expected=(%.3f,%.3f) abs_error=(%.3f,%.3f)\n",
                   test_ds->inputs[i].data[0], test_ds->inputs[i].data[1],
                   pred_x, pred_y, expected_x, expected_y, x_error, y_error);
        }
    }
    printf("\naverage test error: x=%.4f y=%.4f over %d held-out examples\n",
           total_x_error / (float)test_ds->num_examples,
           total_y_error / (float)test_ds->num_examples,
           test_ds->num_examples);

    free_mat(&predicted);
    free_dataloader(dl);
    free_dataset(train_ds);
    free_dataset(test_ds);
    free_trained_model(model);
    return 0;
}
