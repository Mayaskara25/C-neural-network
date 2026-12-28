#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "trainer.h"
#include "activation.h"
#include "layer.h"
#include "matrix.h"
#include "loss.h"
#include "model.h"
#include "dataloader.h"
#include "dataset.h"

TrainedModel* create_trained_model(NeuralNetwork *network) {
    TrainedModel *m = (TrainedModel*)malloc(sizeof(TrainedModel));
    if (m == NULL) {
        fprintf(stderr, "error : trained model malloc failed");
        return NULL;
    }
    m->network = network;
    m->input_max.rows = 0; m->input_max.cols = 0; m->input_max.data = NULL;
    m->output_max.rows = 0; m->output_max.cols = 0; m->output_max.data = NULL;
    int in_rows = network->num_of_layers > 0 ? network->layer[0]->in_size : 0;
    int out_rows = network->num_of_layers > 0 ? network->layer[network->num_of_layers - 1]->out_size : 0;
    m->norm_buf = create_mat(in_rows, 1);
    m->grad_buf = create_mat(out_rows, 1);
    return m;
}

void free_trained_model(TrainedModel *model) {
    free_mat(&model->input_max);
    free_mat(&model->output_max);
    free_mat(&model->norm_buf);
    free_mat(&model->grad_buf);
    free_neural_network(model->network);
    free(model);
}

void normalize_dataset(Dataset *ds, TrainedModel *model) {
    free_mat(&model->input_max);
    free_mat(&model->output_max);
    free_mat(&model->norm_buf);
    free_mat(&model->grad_buf);

    model->input_max = create_mat(ds->input_size, 1);
    model->output_max = create_mat(ds->output_size, 1);
    model->norm_buf = create_mat(ds->input_size, 1);
    model->grad_buf = create_mat(ds->output_size, 1);

    for (int i = 0; i < ds->num_examples; i++) {
        for (int r = 0; r < ds->input_size; r++) {
            float val = fabsf(ds->inputs[i].data[r]);
            if (val > model->input_max.data[r]) model->input_max.data[r] = val;
        }
        for (int r = 0; r < ds->output_size; r++) {
            float val = fabsf(ds->outputs[i].data[r]);
            if (val > model->output_max.data[r]) model->output_max.data[r] = val;
        }
    }

    for (int r = 0; r < ds->input_size; r++) {
        if (model->input_max.data[r] == 0.0f) model->input_max.data[r] = 1.0f;
    }
    for (int r = 0; r < ds->output_size; r++) {
        if (model->output_max.data[r] == 0.0f) model->output_max.data[r] = 1.0f;
    }

    for (int i = 0; i < ds->num_examples; i++) {
        for (int r = 0; r < ds->input_size; r++) {
            ds->inputs[i].data[r] /= model->input_max.data[r];
        }
        for (int r = 0; r < ds->output_size; r++) {
            ds->outputs[i].data[r] /= model->output_max.data[r];
        }
    }
}

float train_one_epoch(TrainedModel *model, DataLoader *dl, float lr, LossID loss_id) {
    Dataset *ds = dl->ds;
    reset_dataloader(dl);
    while (has_next_batch(dl)) {
        BatchRange br = next_batch_range(dl);
        zero_network_accumulators(model->network);
        for (int p = br.start; p < br.end; p++) {
            int idx = dl->indices[p];
            matrix const *output = forward_network(ds->inputs[idx], model->network);
            eval_loss_derivative_into(loss_id, *output, ds->outputs[idx], model->grad_buf);
            backward_and_accumulate_network(model->grad_buf, model->network);
        }
        update_weights_batch(model->network, lr, br.size);
    }
    float total_loss = 0.0f;
    for (int i = 0; i < ds->num_examples; i++) {
        matrix const *out = forward_network(ds->inputs[i], model->network);
        total_loss += eval_loss_direct(loss_id, *out, ds->outputs[i]);
    }
    return total_loss / (float)ds->num_examples;
}

static void print_bar(int epoch, int total, float loss) {
    int bar_width = 40;
    int filled = (int)((float)(epoch + 1) / (float)total * (float)bar_width);
    int pct = (int)((float)(epoch + 1) / (float)total * 100.0f);

    printf("\r  [");
    for (int i = 0; i < bar_width; i++) {
        putchar(i < filled ? '#' : '.');
    }
    printf("]  %3d%%  epoch %d/%d  loss: %.6f", pct, epoch + 1, total, loss);
    fflush(stdout);
}

void train(TrainedModel *model, DataLoader *dl, int epoches, float lr, LossID loss_id) {
    int num_layers = model->network->num_of_layers;
    printf("train: %d layers, %d examples, batch_size=%d, lr=%.4f, epochs=%d\n",
           num_layers, dl->ds->num_examples, dl->batch_size, lr, epoches);

    float loss = 0.0f;
    for (int epoch = 0; epoch < epoches; epoch++) {
        loss = train_one_epoch(model, dl, lr, loss_id);
        print_bar(epoch, epoches, loss);
    }
    printf("\ntrain: done, final loss: %.6f\n", loss);
}

void predict_into(TrainedModel *model, matrix X, matrix out) {
    int in_n = model->input_max.rows;
    for (int i = 0; i < in_n; i++) {
        model->norm_buf.data[i] = X.data[i] / model->input_max.data[i];
    }
    matrix const *output = forward_network(model->norm_buf, model->network);
    int out_n = model->output_max.rows;
    for (int i = 0; i < out_n; i++) {
        out.data[i] = output->data[i] * model->output_max.data[i];
    }
}

matrix predict(TrainedModel *model, matrix X) {
    matrix answer = create_mat(model->output_max.rows, 1);
    predict_into(model, X, answer);
    return answer;
}

void save_model(TrainedModel *model, const char *path) {
    FILE *f = fopen(path, "wb");
    if (f == NULL) {
        fprintf(stderr, " error : could not open file to save model");
        return;
    }
    int magic = 0xFAFF;
    fwrite(&magic, sizeof(int), 1, f);
    fwrite(&model->network->num_of_layers, sizeof(int), 1, f);
    fwrite(&model->input_max.rows, sizeof(int), 1, f);
    fwrite(model->input_max.data, sizeof(float), (size_t)model->input_max.rows, f);
    fwrite(&model->output_max.rows, sizeof(int), 1, f);
    fwrite(model->output_max.data, sizeof(float), (size_t)model->output_max.rows, f);
    for (int i = 0; i < model->network->num_of_layers; i++) {
        DenseLayer *layer = model->network->layer[i];
        int input_size = layer->in_size;
        int output_size = layer->out_size;
        int actID = (int)layer->activation;
        fwrite(&input_size, sizeof(int), 1, f);
        fwrite(&output_size, sizeof(int), 1, f);
        fwrite(&actID, sizeof(int), 1, f);
        fwrite(layer->weights.data, sizeof(float), (size_t)(input_size * output_size), f);
        fwrite(layer->bias.data, sizeof(float), (size_t)output_size, f);
    }
    fclose(f);
    printf("model saved\n");
}

static int checked_fread(void *ptr, size_t size, size_t count, FILE *f) {
    if (fread(ptr, size, count, f) != count) {
        fprintf(stderr, " error : model file truncated or corrupt\n");
        return 0;
    }
    return 1;
}

NeuralNetwork* load_model_network(const char *path, TrainedModel **out_model) {
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        fprintf(stderr, " error : could not open file to read model");
        return NULL;
    }
    int magic;
    if (!checked_fread(&magic, sizeof(int), 1, f)) { fclose(f); return NULL; }
    if (magic != 0xFAFF) {
        fprintf(stderr, " error : invalid model file");
        fclose(f);
        return NULL;
    }
    int num_of_layers;
    if (!checked_fread(&num_of_layers, sizeof(int), 1, f)) { fclose(f); return NULL; }

    int input_max_size;
    if (!checked_fread(&input_max_size, sizeof(int), 1, f)) { fclose(f); return NULL; }
    matrix input_max = create_mat(input_max_size, 1);
    if (!checked_fread(input_max.data, sizeof(float), (size_t)input_max_size, f)) {
        free_mat(&input_max); fclose(f); return NULL;
    }

    int output_max_size;
    if (!checked_fread(&output_max_size, sizeof(int), 1, f)) {
        free_mat(&input_max); fclose(f); return NULL;
    }
    matrix output_max = create_mat(output_max_size, 1);
    if (!checked_fread(output_max.data, sizeof(float), (size_t)output_max_size, f)) {
        free_mat(&input_max); free_mat(&output_max); fclose(f); return NULL;
    }

    NeuralNetwork *nn = create_neural_network();
    for (int i = 0; i < num_of_layers; i++) {
        int input_size, output_size, raw_act;
        if (!checked_fread(&input_size, sizeof(int), 1, f) ||
            !checked_fread(&output_size, sizeof(int), 1, f) ||
            !checked_fread(&raw_act, sizeof(int), 1, f)) {
            free_mat(&input_max); free_mat(&output_max);
            free_neural_network(nn); fclose(f); return NULL;
        }
        ActivationID actID = ACTIVATION_LINEAR;
        if (raw_act >= 0 && raw_act <= 4) {
            actID = (ActivationID)raw_act;
        } else {
            fprintf(stderr, "error : unknown activation id %d in model file, falling back to linear\n", raw_act);
        }

        DenseLayer *layer = create_dense_layer(input_size, output_size, actID);
        if (!checked_fread(layer->weights.data, sizeof(float), (size_t)(input_size * output_size), f) ||
            !checked_fread(layer->bias.data, sizeof(float), (size_t)output_size, f)) {
            free_dense_layer(layer);
            free_mat(&input_max); free_mat(&output_max);
            free_neural_network(nn); fclose(f); return NULL;
        }
        add_layer(nn, layer);
    }
    fclose(f);

    TrainedModel *model = create_trained_model(nn);
    model->input_max = input_max;
    model->output_max = output_max;
    *out_model = model;
    printf("model loaded from %s\n", path);
    return nn;
}
