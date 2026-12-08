#include <Python.h>

#include <ramen-4-deep.h>

#include "module.h"

static PyObject* PyRamen4DeepTokenizer_new(PyTypeObject* subtype, PyObject* args, PyObject* kwargs) {
    static char *kwlist[] = {"model", NULL};
    PyObject* model = NULL;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O!", kwlist, &PyRamen4DeepModel_Type, &model)) {
        return NULL;
    }

    PyRamen4DeepTokenizer* self = (PyRamen4DeepTokenizer*) subtype->tp_alloc(subtype, 0);
    if (self == NULL) {
        return NULL;
    }

    const enum ramen_4_deep_status status = ramen_4_deep_model_get_tokenizer(
        ((const PyRamen4DeepModel*) model)->handle,
        &self->handle);
    if (status != ramen_4_deep_status_success) {
        // TODO: set exception
        return NULL;
    }

    return (PyObject*) self;
}

static void PyRamen4DeepTokenizer_dealloc(PyRamen4DeepTokenizer* self) {
    (void) ramen_4_deep_tokenizer_release(self->handle);
    self->handle = NULL;
    PyObject_Del((PyObject*) self);
}

static PyObject* PyRamen4DeepTokenizer_copy(PyRamen4DeepTokenizer* self) {
    PyRamen4DeepTokenizer* copy = (PyRamen4DeepTokenizer*) PyObject_New(PyRamen4DeepTokenizer, Py_TYPE(self));
    if (copy == NULL) {
        return NULL;
    }

    (void) ramen_4_deep_tokenizer_retain(self->handle);
    copy->handle = self->handle;
    return (PyObject*) copy;
}

static PyObject* PyRamen4DeepTokenizer_encode_special_token(PyRamen4DeepTokenizer* self, PyObject* arg) {
    if (PyUnicode_Check(arg)) {
        const char* string_ptr = PyUnicode_AsUTF8(arg);
        if (string_ptr == NULL) {
            return NULL;
        }

        enum ramen_4_deep_special_token token_type = ramen_4_deep_special_token_invalid;
        if (strcmp(string_ptr, "<|return|>") == 0) {
            token_type = ramen_4_deep_special_token_return;
        } else if (strcmp(string_ptr, "<|start|>") == 0) {
            token_type = ramen_4_deep_special_token_start;
        } else if (strcmp(string_ptr, "<|message|>") == 0) {
            token_type = ramen_4_deep_special_token_message;
        } else if (strcmp(string_ptr, "<|end|>") == 0) {
            token_type = ramen_4_deep_special_token_end;
        } else if (strcmp(string_ptr, "<|refusal|>") == 0) {
            token_type = ramen_4_deep_special_token_refusal;
        } else if (strcmp(string_ptr, "<|constrain|>") == 0) {
            token_type = ramen_4_deep_special_token_constrain;
        } else if (strcmp(string_ptr, "<|channel|>") == 0) {
            token_type = ramen_4_deep_special_token_channel;
        } else if (strcmp(string_ptr, "<|call|>") == 0) {
            token_type = ramen_4_deep_special_token_call;
        } else if (strcmp(string_ptr, "<|untrusted|>") == 0) {
            token_type = ramen_4_deep_special_token_untrusted;
        } else if (strcmp(string_ptr, "<|end_untrusted|>") == 0) {
            token_type = ramen_4_deep_special_token_end_untrusted;
        } else {
            PyErr_Format(PyExc_ValueError, "unrecognized special token: %s", string_ptr);
            return NULL;
        }

        uint32_t token_id = UINT32_MAX;
        const enum ramen_4_deep_status status = ramen_4_deep_tokenizer_get_special_token_id(
            self->handle, token_type, &token_id);
        if (status != ramen_4_deep_status_success || token_id == UINT32_MAX) {
            PyErr_Format(PyExc_ValueError, "tokenizer does not support the %s token", string_ptr);
            return NULL;
        }

        return PyLong_FromUnsignedLong((unsigned long) token_id);
    } else {
        PyErr_SetString(PyExc_TypeError, "string argument expected");
        return NULL;
    }
}

static PyObject* PyRamen4DeepTokenizer_decode(PyRamen4DeepTokenizer* self, PyObject* args, PyObject* kwargs) {
    static char *kwlist[] = {"token", NULL};
    unsigned int token = 0; // Default to 0 if None

    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "I", kwlist, &token)) {
        return NULL;
    }

    const void* token_ptr = NULL;
    size_t token_size = 0;
    const enum ramen_4_deep_status status = ramen_4_deep_tokenizer_decode(self->handle, (uint32_t) token, &token_ptr, &token_size);
    if (status != ramen_4_deep_status_success) {
        // TODO: set exception
        return NULL;
    }

    return PyBytes_FromStringAndSize((const char*) token_ptr, (Py_ssize_t) token_size);
}

static PyMethodDef PyRamen4DeepTokenizer_methods[] = {
    {"__copy__", (PyCFunction) PyRamen4DeepTokenizer_copy, METH_NOARGS, "Create a copy of the Tokenizer"},
    {"encode_special_token", (PyCFunction) PyRamen4DeepTokenizer_encode_special_token, METH_O, "Query ID of a special token"},
    {"decode", (PyCFunction) PyRamen4DeepTokenizer_decode, METH_VARARGS | METH_KEYWORDS, "Convert text token ID to bytes"},
    {NULL},
};

static PyObject* PyRamen4DeepTokenizer_get_num_text_tokens(PyRamen4DeepTokenizer* self, void* closure) {
    uint32_t num_text_tokens = 0;
    const enum ramen_4_deep_status status = ramen_4_deep_tokenizer_get_num_text_tokens(self->handle, &num_text_tokens);
    if (status != ramen_4_deep_status_success) {
        // TODO: set exception
        return NULL;
    }

    return PyLong_FromUnsignedLong((unsigned long) num_text_tokens);
}

static PyObject* PyRamen4DeepTokenizer_get_num_special_tokens(PyRamen4DeepTokenizer* self, void* closure) {
    uint32_t num_special_tokens = 0;
    const enum ramen_4_deep_status status = ramen_4_deep_tokenizer_get_num_special_tokens(self->handle, &num_special_tokens);
    if (status != ramen_4_deep_status_success) {
        // TODO: set exception
        return NULL;
    }

    return PyLong_FromUnsignedLong((unsigned long) num_special_tokens);
}

static PyObject* PyRamen4DeepTokenizer_get_num_tokens(PyRamen4DeepTokenizer* self, void* closure) {
    uint32_t num_tokens = 0;
    const enum ramen_4_deep_status status = ramen_4_deep_tokenizer_get_num_tokens(self->handle, &num_tokens);
    if (status != ramen_4_deep_status_success) {
        // TODO: set exception
        return NULL;
    }

    return PyLong_FromUnsignedLong((unsigned long) num_tokens);
}

static PyGetSetDef PyRamen4DeepTokenizer_getseters[] = {
    (PyGetSetDef) {
        .name = "num_tokens",
        .get = (getter) PyRamen4DeepTokenizer_get_num_tokens,
        .doc = "Total number of tokens in the tokenizer dictionary",
    },
    (PyGetSetDef) {
        .name = "num_text_tokens",
        .get = (getter) PyRamen4DeepTokenizer_get_num_text_tokens,
        .doc = "Number of text tokens in the tokenizer dictionary",
    },
    (PyGetSetDef) {
        .name = "num_special_tokens",
        .get = (getter) PyRamen4DeepTokenizer_get_num_special_tokens,
        .doc = "Number of special tokens in the tokenizer dictionary",
    },
    {NULL}  /* Sentinel */
};

PyTypeObject PyRamen4DeepTokenizer_Type = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "ramen_4_deep.Tokenizer",
    .tp_basicsize = sizeof(PyRamen4DeepTokenizer),
    .tp_flags = 0
        | Py_TPFLAGS_DEFAULT
        | Py_TPFLAGS_BASETYPE,
    .tp_doc = "Tokenizer object",
    .tp_methods = PyRamen4DeepTokenizer_methods,
    .tp_getset = PyRamen4DeepTokenizer_getseters,
    .tp_new = PyRamen4DeepTokenizer_new,
    .tp_dealloc = (destructor) PyRamen4DeepTokenizer_dealloc,
};
