#include "cg_tests.h"
#include "memspace.h"
cg_memspace_t *new_memspace(int m) {

    double bytes = sizeof(double);

    cg_memspace_t *memspace = (cg_memspace_t *)malloc(sizeof(cg_memspace_t));

    memspace->r = (void *)xmalloc((size_t) m * bytes);
    memspace->u = (void *)xmalloc((size_t) m * bytes);
    memspace->p = (void *)xmalloc((size_t) m * bytes);
    memspace->s = (void *)xmalloc((size_t) m * bytes);

    return memspace;
}

void free_memspace(cg_memspace_t *memspace) {
    free(memspace->r);
    free(memspace->u);
    free(memspace->p);
    free(memspace->s);
    free(memspace);
}

