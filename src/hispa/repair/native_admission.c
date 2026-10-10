/* Read-only NumPy 2.0.2 dispatch bindings. No callback invocation or authority.
 * Source ABI: numpy/_core/src/multiarray/arrayfunction_override.c, v2.0.2.
 * A qualified loader must verify NumPy, interpreter and this binary's payloads
 * before inspecting objects. This source alone is not native admission.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <string.h>
#include <stddef.h>
#include <stdint.h>

#if PY_MAJOR_VERSION != 3 || PY_MINOR_VERSION != 12
#error "Repair native inspector requires the declared CPython 3.12 ABI"
#endif
#ifdef Py_TRACE_REFS
#error "Trace-ref interpreter layout is not supported"
#endif

typedef struct {
    PyObject_HEAD
    vectorcallfunc vectorcall;
    PyObject *dict;
    PyObject *relevant_arg_func;
    PyObject *default_impl;
    PyObject *dispatcher_name;
    PyObject *public_name;
} RepairArrayDispatcher;

static PyObject *
read_numpy_dispatch(PyObject *module, PyObject *args)
{
    (void)module;
    PyObject *value, *expected_type;
    if (!PyArg_ParseTuple(args, "OO:read_numpy_dispatch", &value, &expected_type)) {
        return NULL;
    }
    if (sizeof(void *) != 8 || sizeof(PyObject) != 16 ||
        !PyType_Check(expected_type) || Py_TYPE(value) != (PyTypeObject *)expected_type) {
        PyErr_SetString(PyExc_TypeError, "exact qualified dispatcher and 64-bit release ABI required");
        return NULL;
    }
    PyTypeObject *type = Py_TYPE(value);
    if (type->tp_flags & Py_TPFLAGS_HEAPTYPE ||
        !(type->tp_flags & Py_TPFLAGS_IMMUTABLETYPE) ||
        strcmp(type->tp_name, "numpy._ArrayFunctionDispatcher") != 0 ||
        type->tp_basicsize != (Py_ssize_t)sizeof(RepairArrayDispatcher) ||
        type->tp_itemsize != 0 ||
        type->tp_dictoffset != (Py_ssize_t)offsetof(RepairArrayDispatcher, dict) ||
        type->tp_vectorcall_offset != (Py_ssize_t)offsetof(RepairArrayDispatcher, vectorcall)) {
        PyErr_SetString(PyExc_TypeError, "unsupported NumPy dispatcher layout or mutable type");
        return NULL;
    }
    RepairArrayDispatcher *object = (RepairArrayDispatcher *)value;
    if (object->vectorcall == NULL || object->default_impl == NULL ||
        !PyFunction_Check(object->default_impl) || object->dict == NULL ||
        !PyDict_CheckExact(object->dict) || PyDict_Size(object->dict) > 256 ||
        (object->relevant_arg_func != NULL && !PyFunction_Check(object->relevant_arg_func))) {
        PyErr_SetString(PyExc_TypeError, "unsupported dispatcher callback or metadata population");
        return NULL;
    }
    /* Return owned references under the GIL, without attribute lookup. The
     * relevant-args function is inaccessible through the ordinary public
     * __wrapped__ metadata; default_impl is the actual dispatched function.
     * Keep the original metadata dictionary identity for process-local guards.
     */
    PyObject *result = PyDict_New();
    PyObject *metadata = Py_NewRef(object->dict);
    if (result == NULL || metadata == NULL) {
        Py_XDECREF(result);
        Py_XDECREF(metadata);
        return NULL;
    }
    if (PyDict_SetItemString(result, "implementation", object->default_impl) < 0 ||
        PyDict_SetItemString(result, "relevant_args",
            object->relevant_arg_func == NULL ? Py_None : object->relevant_arg_func) < 0 ||
        PyDict_SetItemString(result, "metadata", metadata) < 0) {
        Py_DECREF(result);
        Py_DECREF(metadata);
        return NULL;
    }
    Py_DECREF(metadata);
    return result;
}


/* Numba 0.60.0 _dynfunc.c: exact closure and environment payload layout.
 * The loader must attest _dynfunc and its original type slots first. These
 * primitives read an actual PyCFunction/closure binding, never execute it.
 * Address is process-local guard material, not a portable artifact hash.
 */
typedef struct {
    PyObject_HEAD
    PyObject *globals;
    PyObject *consts;
} RepairNumbaEnvironment;

typedef struct {
    PyObject_VAR_HEAD
    RepairNumbaEnvironment *env;
    PyMethodDef def;
    PyObject *keepalive;
    PyObject *weakreflist;
} RepairNumbaClosure;

static PyObject *
read_numba_entrypoint(PyObject *module, PyObject *args)
{
    (void)module;
    PyObject *value, *closure_type, *environment_type;
    if (!PyArg_ParseTuple(args, "OOO:read_numba_entrypoint", &value,
                          &closure_type, &environment_type)) {
        return NULL;
    }
    if (sizeof(void *) != 8 || sizeof(PyObject) != 16 ||
        Py_TYPE(value) != &PyCFunction_Type || !PyType_Check(closure_type) ||
        !PyType_Check(environment_type)) {
        PyErr_SetString(PyExc_TypeError, "exact qualified native function/types required");
        return NULL;
    }
    PyTypeObject *ct = (PyTypeObject *)closure_type;
    PyTypeObject *et = (PyTypeObject *)environment_type;
    if ((ct->tp_flags & Py_TPFLAGS_HEAPTYPE) ||
        !(ct->tp_flags & Py_TPFLAGS_IMMUTABLETYPE) ||
        strcmp(ct->tp_name, "_dynfunc._Closure") != 0 ||
        ct->tp_basicsize != (Py_ssize_t)sizeof(RepairNumbaClosure) ||
        ct->tp_itemsize != 0 ||
        (et->tp_flags & Py_TPFLAGS_HEAPTYPE) ||
        !(et->tp_flags & Py_TPFLAGS_IMMUTABLETYPE) ||
        strcmp(et->tp_name, "_dynfunc.Environment") != 0 ||
        et->tp_basicsize != (Py_ssize_t)sizeof(RepairNumbaEnvironment) ||
        et->tp_itemsize != 0) {
        PyErr_SetString(PyExc_TypeError, "unsupported Numba closure/environment ABI");
        return NULL;
    }
    PyObject *owner = PyCFunction_GetSelf(value);
    if (owner == NULL || Py_TYPE(owner) != ct || Py_SIZE(owner) != 0) {
        PyErr_SetString(PyExc_TypeError, "entry point has no original exact Numba closure");
        return NULL;
    }
    RepairNumbaClosure *closure = (RepairNumbaClosure *)owner;
    if (((PyCFunctionObject *)value)->m_ml != &closure->def ||
        closure->def.ml_meth == NULL ||
        closure->def.ml_flags != (METH_VARARGS | METH_KEYWORDS) ||
        PyCFunction_GetFunction(value) != closure->def.ml_meth ||
        closure->env == NULL ||
        !PyObject_TypeCheck((PyObject *)closure->env, et) ||
        closure->env->globals == NULL || closure->env->consts == NULL ||
        !PyDict_CheckExact(closure->env->globals) ||
        !PyList_CheckExact(closure->env->consts) ||
        PyDict_Size(closure->env->globals) > 16384 ||
        PyList_Size(closure->env->consts) > 256) {
        PyErr_SetString(PyExc_TypeError, "unsupported actual compiled environment or entry point");
        return NULL;
    }
    return Py_BuildValue("{s:O,s:O,s:O,s:O,s:O,s:K}",
        "closure", owner, "environment", (PyObject *)closure->env,
        "globals", closure->env->globals, "constants", closure->env->consts,
        "keepalive", closure->keepalive == NULL ? Py_None : closure->keepalive,
        "entrypoint_address", (unsigned long long)(uintptr_t)closure->def.ml_meth);
}

static PyMethodDef methods[] = {
    {"read_numpy_dispatch", read_numpy_dispatch, METH_VARARGS,
     "Read actual sealed NumPy callback bindings; never call them."},
    {"read_numba_entrypoint", read_numba_entrypoint, METH_VARARGS,
     "Read actual compiled closure/environment bindings without invocation."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef definition = {
    PyModuleDef_HEAD_INIT,
    "_native_admission",
    "Qualified read-only repair ABI inspection primitives.",
    -1,
    methods,
    NULL, NULL, NULL, NULL
};

PyMODINIT_FUNC PyInit__native_admission(void)
{
    return PyModule_Create(&definition);
}
