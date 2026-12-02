#ifndef MEMSPACE_H
#define MEMSPACE_H

#include <stdlib.h>

typedef struct {
    void *r;
    void *u;
    void *p;
    void *s;
} cg_memspace_t;

cg_memspace_t *new_memspace(int m);
void free_memspace(cg_memspace_t *memspace);

#endif
