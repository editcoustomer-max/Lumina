#include <Python.h>

#include <ramen-4-deep.h>

typedef struct {
    PyObject_HEAD
    ramen_4_deep_model_t handle;
} PyRamen4DeepModel;

typedef struct {
    PyObject_HEAD
    ramen_4_deep_tokenizer_t handle;
} PyRamen4DeepTokenizer;

typedef struct {
    PyObject_HEAD
    ramen_4_deep_context_t handle;
} PyRamen4DeepContext;

extern PyTypeObject PyRamen4DeepModel_Type;
extern PyTypeObject PyRamen4DeepTokenizer_Type;
extern PyTypeObject PyRamen4DeepContext_Type;
