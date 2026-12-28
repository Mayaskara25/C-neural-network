#include "dataloader.h"
#include <stdlib.h>
#include <stdio.h>

static void shuffle(DataLoader *dl) {
    for (int i = dl->ds->num_examples - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        int temp = dl->indices[i];
        dl->indices[i] = dl->indices[j];
        dl->indices[j] = temp;
    }
}

DataLoader* create_dataloader(Dataset *ds, int batch_size) {
    DataLoader *dl = (DataLoader*)malloc(sizeof(DataLoader));
    if (dl == NULL) {
        fprintf(stderr, "Error : dataloader malloc failed");
        return NULL;
    }
    dl->ds = ds;
    dl->batch_size = batch_size;
    dl->current_pos = 0;
    dl->indices = (int*)malloc(ds->num_examples * sizeof(int));
    if (dl->indices == NULL) {
        fprintf(stderr, "Error : indices malloc failed");
        free(dl);
        return NULL;
    }
    for (int i = 0; i < ds->num_examples; i++) dl->indices[i] = i;
    shuffle(dl);
    return dl;
}

void reset_dataloader(DataLoader *dl) {
    dl->current_pos = 0;
    shuffle(dl);
}

int has_next_batch(DataLoader *dl) {
    return dl->current_pos < dl->ds->num_examples;
}

BatchRange next_batch_range(DataLoader *dl) {
    int remaining = dl->ds->num_examples - dl->current_pos;
    int size = remaining < dl->batch_size ? remaining : dl->batch_size;
    BatchRange br;
    br.start = dl->current_pos;
    br.end = dl->current_pos + size;
    br.size = size;
    dl->current_pos += size;
    return br;
}

void free_dataloader(DataLoader *dl) {
    free(dl->indices);
    free(dl);
}
