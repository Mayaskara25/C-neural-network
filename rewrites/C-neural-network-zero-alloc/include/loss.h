#ifndef LOSS_H
#define LOSS_H

#include "matrix.h"

typedef enum {
    LOSS_MSE = 0,
    LOSS_MAE = 1,
    LOSS_HUBER = 2
} LossID;

float mse_direct(matrix y_predicted, matrix y_actual);
float mse(matrix y_predicted, matrix y_actual);
void mse_derivative_into(matrix y_predicted, matrix y_actual, matrix out);
matrix mse_derivative(matrix y_predicted, matrix y_actual);

float mae_direct(matrix y_predicted, matrix y_actual);
float mae(matrix y_predicted, matrix y_actual);
void mae_derivative_into(matrix y_predicted, matrix y_actual, matrix out);
matrix mae_derivative(matrix y_predicted, matrix y_actual);

float huber_direct(matrix y_predicted, matrix y_actual);
float huber(matrix y_predicted, matrix y_actual);
void huber_derivative_into(matrix y_predicted, matrix y_actual, matrix out);
matrix huber_derivative(matrix y_predicted, matrix y_actual);

// NOT wired into LossID/train() yet -- keep for later (matches original C project).
float binary_cross_entropy(matrix y_predicted, matrix y_actual);
matrix binary_cross_entropy_derivative(matrix y_predicted, matrix y_actual);

float eval_loss_direct(LossID id, matrix y_predicted, matrix y_actual);
void eval_loss_derivative_into(LossID id, matrix y_predicted, matrix y_actual, matrix out);

#endif
