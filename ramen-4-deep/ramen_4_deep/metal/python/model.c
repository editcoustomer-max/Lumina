#include <Python.h>

#include <ramen-4-deep.h>

#include "module.h"


static int PyRamen4DeepModel_init(PyRamen4DeepModel* self, PyObject* args, PyObject* kwargs) {
    enum ramen_4_deep_status status;
    const char* filepath;

    if (!PyArg_ParseTuple(args, "s", &filepath)) {
        return -1;
    }
    status = ramen_4_deep_model_create_from_file(filepath, &self->handle);
    if (status != ramen_4_deep_status_success) {
        // TODO: set exception
        return -1;
    }
    return 0;
}

static void PyRamen4DeepModel_dealloc(PyRamen4DeepModel* self) {
    (void) ramen_4_deep_model_release(self->handle);
    self->handle = NULL;
    PyObject_Del((PyObject*) self);
}

static PyObject* PyRamen4DeepModel_copy(PyRamen4DeepModel* self) {
    PyRamen4DeepModel* copy = (PyRamen4DeepModel*) PyObject_New(PyRamen4DeepModel, Py_TYPE(self));
    if (copy == NULL) {
        return NULL;
    }

    (void) ramen_4_deep_model_retain(self->handle);
    copy->handle = self->handle;
    return (PyObject*) copy;
}

static PyMethodDef PyRamen4DeepModel_methods[] = {
    {"__copy__", (PyCFunction) PyRamen4DeepModel_copy, METH_NOARGS, "Create a copy of the Model"},
    {NULL},
};

static PyObject *PyRamen4DeepModel_get_max_context_length(PyRamen4DeepModel* self, void* closure) {
    size_t max_context_length = 0;
    const enum ramen_4_deep_status status = ramen_4_deep_model_get_max_context_length(self->handle, &max_context_length);
    if (status != ramen_4_deep_status_success) {
        // TODO: set exception
        return NULL;
    }

    return PyLong_FromSize_t(max_context_length);
}

static PyObject *PyRamen4DeepModel_get_tokenizer(PyRamen4DeepModel* self, void* closure) {
    PyObject* args = PyTuple_Pack(1, self);
    if (args == NULL) {
        return NULL;
    }

    PyObject* tokenizer = PyObject_CallObject((PyObject*) &PyRamen4DeepTokenizer_Type, args);
    Py_DECREF(args);
    return tokenizer;
}

static PyGetSetDef PyRamen4DeepModel_getseters[] = {
    (PyGetSetDef) {
        .name = "max_context_length",
        .get = (getter) PyRamen4DeepModel_get_max_context_length,
        .doc = "Maximum context length supported by the model",
    },
    (PyGetSetDef) {
        .name = "tokenizer",
        .get = (getter) PyRamen4DeepModel_get_tokenizer,
        .doc = "Tokenizer object associated with the model",
    },
    {NULL}  // Sentinel
};

PyTypeObject PyRamen4DeepModel_Type = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "ramen_4_deep.Model",
    .tp_basicsize = sizeof(PyRamen4DeepModel),
    .tp_flags = 0
        | Py_TPFLAGS_DEFAULT
        | Py_TPFLAGS_BASETYPE,
    .tp_doc = "Model object",
    .tp_methods = PyRamen4DeepModel_methods,
    .tp_getset = PyRamen4DeepModel_getseters,
    .tp_new = PyType_GenericNew,
    .tp_init = (initproc) PyRamen4DeepModel_init,
    .tp_dealloc = (destructor) PyRamen4DeepModel_dealloc,
};
