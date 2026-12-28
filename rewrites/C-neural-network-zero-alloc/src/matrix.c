#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "matrix.h"

void print_mat(matrix a) {
    for (int i = 0; i < a.rows; i++) {
        for (int j = 0; j < a.cols; j++) {
            printf("%f\t", mat_at(a, i, j));
        }
        printf("\n");
    }
}

void input_mat(matrix a) {
    for (int i = 0; i < a.rows; i++) {
        for (int j = 0; j < a.cols; j++) {
            if (scanf("%f", &mat_at(a, i, j)) != 1) {
                fprintf(stderr, "error : invalid or missing input, matrix incomplete\n");
                return;
            }
        }
    }
}

matrix create_mat(int row, int col) {
    matrix m;
    m.rows = row;
    m.cols = col;
    if (row <= 0 || col <= 0) {
        m.data = NULL;
        return m;
    }
    m.data = (float*)calloc((size_t)(row * col), sizeof(float));
    if (m.data == NULL) {
        fprintf(stderr, "Error = create_mat failed as malloc failed");
        m.rows = 0;
        m.cols = 0;
        return m;
    }
    return m;
}

matrix copy_mat(matrix a) {
    matrix c = create_mat(a.rows, a.cols);
    int total = a.rows * a.cols;
    if (total > 0 && c.data != NULL && a.data != NULL) {
        memcpy(c.data, a.data, (size_t)total * sizeof(float));
    }
    return c;
}

void copy_into(matrix src, matrix dst) {
    int total = src.rows * src.cols;
    if (total > 0) {
        memcpy(dst.data, src.data, (size_t)total * sizeof(float));
    }
}

void free_mat(matrix *a) {
    if (a->data != NULL) {
        free(a->data);
        a->data = NULL;
        a->rows = 0;
        a->cols = 0;
    }
}

void zero_mat(matrix a) {
    int total = a.rows * a.cols;
    if (total > 0 && a.data != NULL) {
        memset(a.data, 0, (size_t)total * sizeof(float));
    }
}

void rand_init_mat(matrix a) {
    int total = a.rows * a.cols;
    for (int i = 0; i < total; i++) {
        a.data[i] = (((float)rand() / (float)RAND_MAX) * 2.0f) - 1.0f;
    }
}

void xavier_init_mat(matrix a, int input_size) {
    float limit = 1.0f / sqrtf((float)input_size);
    int total = a.rows * a.cols;
    for (int i = 0; i < total; i++) {
        a.data[i] = ((((float)rand() / (float)RAND_MAX) * 2.0f) - 1.0f) * limit;
    }
}

void he_init_mat(matrix a, int input_size) {
    float limit = sqrtf(2.0f / (float)input_size);
    int total = a.rows * a.cols;
    for (int i = 0; i < total; i++) {
        a.data[i] = ((((float)rand() / (float)RAND_MAX) * 2.0f) - 1.0f) * limit;
    }
}

matrix add_mat(matrix a, matrix b) {
    if (a.rows != b.rows || a.cols != b.cols) {
        mat_error("matrices not compatable for addition");
    }
    matrix c = create_mat(a.rows, a.cols);
    int total = a.rows * a.cols;
    for (int i = 0; i < total; i++) c.data[i] = a.data[i] + b.data[i];
    return c;
}

matrix sub_mat(matrix a, matrix b) {
    if (a.rows != b.rows || a.cols != b.cols) {
        mat_error("matrices not compatable for subtraction");
    }
    matrix c = create_mat(a.rows, a.cols);
    int total = a.rows * a.cols;
    for (int i = 0; i < total; i++) c.data[i] = a.data[i] - b.data[i];
    return c;
}

matrix scalarmul_mat(matrix a, float b) {
    matrix c = create_mat(a.rows, a.cols);
    int total = a.rows * a.cols;
    for (int i = 0; i < total; i++) c.data[i] = a.data[i] * b;
    return c;
}

matrix mul_mat(matrix a, matrix b) {
    if (a.cols != b.rows) {
        mat_error("matrices not compatable for multiplication");
    }
    matrix c = create_mat(a.rows, b.cols);
    for (int i = 0; i < a.rows; i++) {
        int row_a = i * a.cols;
        int row_c = i * b.cols;
        for (int j = 0; j < b.cols; j++) {
            float sum = 0.0f;
            for (int k = 0; k < a.cols; k++) {
                sum += a.data[row_a + k] * b.data[k * b.cols + j];
            }
            c.data[row_c + j] = sum;
        }
    }
    return c;
}

matrix transpose_mat(matrix a) {
    matrix c = create_mat(a.cols, a.rows);
    for (int i = 0; i < a.cols; i++) {
        int row_c = i * a.rows;
        for (int j = 0; j < a.rows; j++) {
            c.data[row_c + j] = a.data[j * a.cols + i];
        }
    }
    return c;
}

matrix elemul_mat(matrix a, matrix b) {
    if (a.rows != b.rows || a.cols != b.cols) {
        mat_error("matrices not compatable for element wise multiplication");
    }
    matrix c = create_mat(a.rows, a.cols);
    int total = a.rows * a.cols;
    for (int i = 0; i < total; i++) c.data[i] = a.data[i] * b.data[i];
    return c;
}

matrix elediv_mat(matrix a, matrix b) {
    if (a.rows != b.rows || a.cols != b.cols) {
        mat_error("matrices not compatable for element wise division");
    }
    matrix c = create_mat(a.rows, a.cols);
    int total = a.rows * a.cols;
    for (int i = 0; i < total; i++) c.data[i] = a.data[i] / b.data[i];
    return c;
}

matrix other_op_mat(matrix a, float (*fn)(float)) {
    matrix c = create_mat(a.rows, a.cols);
    int total = a.rows * a.cols;
    for (int i = 0; i < total; i++) c.data[i] = fn(a.data[i]);
    return c;
}

float find_max(matrix a) {
    float max_val = a.data[0];
    int total = a.rows * a.cols;
    for (int i = 1; i < total; i++) {
        if (a.data[i] > max_val) max_val = a.data[i];
    }
    return max_val;
}

float find_max_abs(matrix a) {
    float max_val = fabsf(a.data[0]);
    int total = a.rows * a.cols;
    for (int i = 1; i < total; i++) {
        float val = fabsf(a.data[i]);
        if (val > max_val) max_val = val;
    }
    return max_val;
}
