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


/* Numba 0.60.0 _dispatcher.cpp, Linux libstdc++ three-pointer vector ABI.
 * DRAFT: independently qualify actual interpreter/compiler/Numba bytes before
 * calling. This does not invoke C++ methods, JIT, overload resolution or policy.
 * Borrowed native function pointers are compared to owned qualified entry points
 * before any object dereference; a changed Python overload map must fail closed.
 */
typedef struct {
    uintptr_t begin, end, capacity;
} RepairVectorHeader;

typedef struct {
    PyObject_HEAD
    char can_compile, can_fallback, exact_match_required;
    PyObject *fallbackdef;
    int fold_args, has_stararg;
    PyObject *argnames, *defargs;
    int argct;
    void *type_manager;
    RepairVectorHeader functions, overloads;
} RepairNumbaDispatcher;

static int
vector_count(RepairVectorHeader v, size_t item_size, size_t maximum, size_t *count)
{
    if (v.begin == 0) {
        if (v.end != 0 || v.capacity != 0) return 0;
        *count = 0;
        return 1;
    }
    if (v.begin > v.end || v.end > v.capacity ||
        v.begin % item_size || (v.end - v.begin) % item_size ||
        (v.capacity - v.begin) % item_size ||
        (v.capacity - v.begin) / item_size > maximum) return 0;
    *count = (v.end - v.begin) / item_size;
    return *count <= maximum;
}

static PyObject *
read_numba_dispatch_table(PyObject *module, PyObject *args)
{
    (void)module;
    PyObject *value, *expected_cpu_type, *expected_native_type, *owned_entries;
    if (!PyArg_ParseTuple(args, "OOOO:read_numba_dispatch_table", &value,
                         &expected_cpu_type, &expected_native_type, &owned_entries)) return NULL;
    if (sizeof(void *) != 8 || sizeof(PyObject) != 16 || sizeof(int) != 4 ||
        !PyType_Check(expected_cpu_type) || !PyType_Check(expected_native_type) ||
        Py_TYPE(value) != (PyTypeObject *)expected_cpu_type ||
        !PyObject_TypeCheck(value, (PyTypeObject *)expected_native_type) ||
        !PyTuple_CheckExact(owned_entries) ||
        PyTuple_GET_SIZE(owned_entries) < 1 || PyTuple_GET_SIZE(owned_entries) > 32) {
        PyErr_SetString(PyExc_TypeError, "exact qualified dispatcher types and owned entries required");
        return NULL;
    }
    PyTypeObject *base = (PyTypeObject *)expected_native_type;
    if (base->tp_flags & Py_TPFLAGS_HEAPTYPE ||
        !(base->tp_flags & Py_TPFLAGS_IMMUTABLETYPE) ||
        strcmp(base->tp_name, "_dispatcher.Dispatcher") != 0 ||
        base->tp_basicsize != (Py_ssize_t)sizeof(RepairNumbaDispatcher) ||
        base->tp_itemsize != 0 || Py_TYPE(value)->tp_basicsize < base->tp_basicsize) {
        PyErr_SetString(PyExc_TypeError, "unsupported native dispatcher/vector layout");
        return NULL;
    }
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(owned_entries); ++i) {
        PyObject *entry = PyTuple_GET_ITEM(owned_entries, i);
        if (Py_TYPE(entry) != &PyCFunction_Type) {
            PyErr_SetString(PyExc_TypeError, "owned entries must be actual exact native callables");
            return NULL;
        }
        for (Py_ssize_t j = 0; j < i; ++j) {
            if (PyTuple_GET_ITEM(owned_entries, j) == entry) {
                PyErr_SetString(PyExc_TypeError, "duplicate owned native entry point");
                return NULL;
            }
        }
    }
    /* Copy representation rather than treating C++ vectors as C objects. */
    RepairNumbaDispatcher object;
    memcpy(&object, value, sizeof(object));
    size_t functions, types_count;
    if (object.argct < 0 || object.argct > 32 || object.type_manager == NULL ||
        object.can_compile < 0 || object.can_compile > 1 ||
        object.can_fallback != 0 || object.has_stararg != 0 ||
        object.fold_args < 0 || object.fold_args > 1 ||
        object.exact_match_required < 0 || object.exact_match_required > 1 ||
        object.fallbackdef != NULL || object.argnames == NULL || object.defargs == NULL ||
        !PyTuple_CheckExact(object.argnames) ||
        !PyTuple_CheckExact(object.defargs) ||
        PyTuple_GET_SIZE(object.argnames) != object.argct ||
        PyTuple_GET_SIZE(object.defargs) > object.argct ||
        !vector_count(object.functions, sizeof(PyObject *), 32, &functions) ||
        !vector_count(object.overloads, sizeof(int), 1024, &types_count) ||
        functions != (size_t)PyTuple_GET_SIZE(owned_entries) ||
        types_count != functions * (size_t)object.argct) {
        PyErr_SetString(PyExc_TypeError, "unsupported or changed actual native overload population");
        return NULL;
    }
    /* No Python allocation is permitted while copying borrowed native buffers:
     * GC callbacks can reenter and mutate the native vectors despite the GIL. */
    PyObject *entries[32];
    int codes[1024];
    for (size_t i = 0; i < functions; ++i) {
        PyObject *pointer;
        memcpy(&pointer, (void *)(object.functions.begin + i * sizeof(pointer)), sizeof(pointer));
        PyObject *owned = NULL;
        for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(owned_entries); ++j) {
            if (pointer == PyTuple_GET_ITEM(owned_entries, j)) owned = pointer;
        }
        if (owned == NULL) {
            PyErr_SetString(PyExc_TypeError, "native table differs from retained owned entry points");
            return NULL;
        }
        for (size_t j = 0; j < i; ++j) {
            if (entries[j] == owned) {
                PyErr_SetString(PyExc_TypeError, "duplicate native dispatch entry");
                return NULL;
            }
        }
        entries[i] = owned; /* owned_entries argument retains these strongly. */
    }
    if (types_count) memcpy(codes, (void *)object.overloads.begin, types_count * sizeof(int));
    for (size_t i = 0; i < types_count; ++i) {
        if (codes[i] < 0) {
            PyErr_SetString(PyExc_TypeError, "unsupported negative native type code");
            return NULL;
        }
    }
    PyObject *names = Py_NewRef(object.argnames);
    PyObject *defaults = Py_NewRef(object.defargs);
    PyObject *ordered = PyTuple_New((Py_ssize_t)functions);
    PyObject *signatures = PyTuple_New((Py_ssize_t)functions);
    PyObject *result = NULL;
    if (ordered == NULL || signatures == NULL) goto failed;
    for (size_t i = 0; i < functions; ++i) {
        PyTuple_SET_ITEM(ordered, (Py_ssize_t)i, Py_NewRef(entries[i]));
        PyObject *signature = PyTuple_New(object.argct);
        if (signature == NULL) goto failed;
        PyTuple_SET_ITEM(signatures, (Py_ssize_t)i, signature);
        for (int j = 0; j < object.argct; ++j) {
            PyObject *number = PyLong_FromLong(codes[i * object.argct + (size_t)j]);
            if (number == NULL) goto failed;
            PyTuple_SET_ITEM(signature, j, number);
        }
    }
    result = Py_BuildValue("{s:O,s:O,s:O,s:O,s:i,s:i,s:i,s:K}",
        "entry_points", ordered, "signature_codes", signatures,
        "argument_names", names, "defaults", defaults,
        "can_compile", (int)object.can_compile, "fold_args", object.fold_args,
        "exact_match_required", (int)object.exact_match_required,
        "type_manager_address", (unsigned long long)(uintptr_t)object.type_manager);
    if (result == NULL) goto failed;
    /* Allocate first, then verify live identity/headers before reading current
     * buffers. A changed header rejects before dereferencing a freed old buffer. */
    RepairNumbaDispatcher live;
    memcpy(&live, value, sizeof(live));
    if (Py_TYPE(value) != (PyTypeObject *)expected_cpu_type ||
        live.argnames != names || live.defargs != defaults ||
        live.argct != object.argct || live.type_manager != object.type_manager ||
        live.fallbackdef != object.fallbackdef || live.can_compile != object.can_compile ||
        live.can_fallback != object.can_fallback || live.fold_args != object.fold_args ||
        live.has_stararg != object.has_stararg ||
        live.exact_match_required != object.exact_match_required ||
        memcmp(&live.functions, &object.functions, sizeof(RepairVectorHeader)) != 0 ||
        memcmp(&live.overloads, &object.overloads, sizeof(RepairVectorHeader)) != 0 ||
        memcmp((void *)live.functions.begin, entries, functions * sizeof(PyObject *)) != 0 ||
        (types_count && memcmp((void *)live.overloads.begin, codes, types_count * sizeof(int)) != 0)) {
        PyErr_SetString(PyExc_TypeError, "native dispatch table changed during result allocation");
        goto failed;
    }
    Py_DECREF(ordered); Py_DECREF(signatures); Py_DECREF(names); Py_DECREF(defaults);
    return result;
failed:
    Py_XDECREF(result); Py_XDECREF(ordered); Py_XDECREF(signatures);
    Py_DECREF(names); Py_DECREF(defaults);
    return NULL;

}

static PyMethodDef methods[] = {
    {"read_numpy_dispatch", read_numpy_dispatch, METH_VARARGS,
     "Read actual sealed NumPy callback bindings; never call them."},
    {"read_numba_entrypoint", read_numba_entrypoint, METH_VARARGS,
     "Read actual compiled closure/environment bindings without invocation."},
    {"read_numba_dispatch_table", read_numba_dispatch_table, METH_VARARGS,
     "Read actual native dispatch entries/signatures without invocation."},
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
