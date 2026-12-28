#ifndef TRAINER_H
#define TRAINER_H

#include "matrix.h"
#include "activation.h"
#include "dataloader.h"
#include "dataset.h"
#include "model.h"
#include "loss.h"

typedef struct {
    NeuralNetwork *network;
    matrix input_max;
    matrix output_max;
    matrix norm_buf;
    matrix grad_buf;
} TrainedModel;

TrainedModel* create_trained_model(NeuralNetwork *network);
void free_trained_model(TrainedModel *model);
void normalize_dataset(Dataset *ds, TrainedModel *model);
float train_one_epoch(TrainedModel *model, DataLoader *dl, float lr, LossID loss_id);
void train(TrainedModel *model, DataLoader *dl, int epoches, float lr, LossID loss_id);
void predict_into(TrainedModel *model, matrix X, matrix out);
matrix predict(TrainedModel *model, matrix X);
void save_model(TrainedModel *model, const char *path);
NeuralNetwork* load_model_network(const char *path, TrainedModel **out_model);

#endif
