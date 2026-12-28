#ifndef DATALOADER_H
#define DATALOADER_H

#include "dataset.h"

typedef struct {
    int start;
    int end;
    int size;
} BatchRange;

typedef struct {
    Dataset *ds;
    int batch_size;
    int current_pos;
    int *indices;
} DataLoader;

DataLoader* create_dataloader(Dataset *ds, int batch_size);
void reset_dataloader(DataLoader *dl);
int has_next_batch(DataLoader *dl);
BatchRange next_batch_range(DataLoader *dl);
void free_dataloader(DataLoader *dl);

#endif
