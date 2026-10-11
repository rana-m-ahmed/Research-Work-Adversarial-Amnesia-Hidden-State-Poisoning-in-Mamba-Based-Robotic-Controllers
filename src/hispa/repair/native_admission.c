/* Read-only NumPy 2.0.2 dispatch bindings. No callback invocation or authority.
 * Source ABI: numpy/_core/src/multiarray/arrayfunction_override.c, v2.0.2.
 * A qualified loader must verify NumPy, interpreter and this binary's payloads
 * before inspecting objects. This source alone is not native admission.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <string.h>
#include <stddef.h>
#include <stdint.h>
#include <structmember.h>
#ifdef __linux__
#include <dlfcn.h>
#endif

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

/* CPython v3.12.13 Modules/_io/_iomodule.h, Linux (no console type field).
 * These types are immutable HEAP types. Their PyObject address is not a native
 * library address. Match the owning module's internal type pointers instead. */
typedef struct {
    int initialized;
    PyObject *unsupported_operation;
    PyTypeObject *iobase, *newline_decoder, *rawiobase, *bufferediobase;
    PyTypeObject *bufferedrwpair, *bufferedrandom, *bufferedreader, *bufferedwriter;
    PyTypeObject *bytesiobuffer, *bytesio, *fileio, *stringio, *textiobase, *textwrapper;
} RepairIOState;

#ifdef __linux__
static PyObject *
native_owner(void *address, void *expected_base)
{
    Dl_info info;
    if (address == NULL) return Py_NewRef(Py_None);
    if (dladdr(address, &info) == 0 || info.dli_fname == NULL ||
        info.dli_fbase == NULL || (expected_base && info.dli_fbase != expected_base)) {
        PyErr_SetString(PyExc_TypeError, "IO native pointer has an unexpected loaded owner");
        return NULL;
    }
    return Py_BuildValue("{s:s,s:K,s:K,s:K}",
        "path", info.dli_fname,
        "library_base", (unsigned long long)(uintptr_t)info.dli_fbase,
        "address", (unsigned long long)(uintptr_t)address,
        "relative_address", (unsigned long long)((uintptr_t)address-(uintptr_t)info.dli_fbase));
}

/* DRAFT pinned Numba0.60.0 / Linux64 libstdc++ ABI only.
 * Loader must retain genuine TypeManager/capsule construction provenance and
 * attest the _typeconv payload/destructor before this primitive is called.
 * A capsule name or caller-supplied destructor address grants no admission.
 */
#define REPAIR_TM_BINS 512
#define REPAIR_TM_RECORDS 4096
typedef struct { int from, to, conversion; } RepairConversion;
typedef struct {
    RepairVectorHeader bins[REPAIR_TM_BINS];
    int count;
} RepairManagerHeader;

static int
manager_copy(void *pointer, RepairManagerHeader *header,
             RepairConversion *records, size_t *sizes)
{
    if (pointer == NULL || (uintptr_t)pointer % sizeof(void *)) return 0;
    memcpy(header, pointer, sizeof(*header));
    if (header->count < 0 || header->count > REPAIR_TM_RECORDS) return 0;
    size_t total = 0;
    for (size_t bin = 0; bin < REPAIR_TM_BINS; ++bin) {
        RepairVectorHeader v = header->bins[bin];
        if (v.begin == 0) {
            if (v.end || v.capacity) return 0;
            sizes[bin] = 0;
            continue;
        }
        /* std::pair<int,int> + enum has four-byte alignment, not 12. */
        if (v.begin % sizeof(int) || v.begin > v.end || v.end > v.capacity ||
            (v.end-v.begin) % sizeof(RepairConversion) ||
            (v.capacity-v.begin) % sizeof(RepairConversion) ||
            (v.capacity-v.begin)/sizeof(RepairConversion) > REPAIR_TM_RECORDS)
            return 0;
        sizes[bin] = (v.end-v.begin)/sizeof(RepairConversion);
        if (sizes[bin] > REPAIR_TM_RECORDS-total) return 0;
        if (sizes[bin])
            memcpy(records+total, (void *)v.begin,
                   sizes[bin]*sizeof(RepairConversion));
        for (size_t j = 0; j < sizes[bin]; ++j) {
            RepairConversion r = records[total+j];
            if (r.from < 0 || r.to < 0 || r.conversion < 3 || r.conversion > 5 ||
                (((unsigned int)r.from ^ (unsigned int)r.to) & 511U) != bin)
                return 0;
            for (size_t k = 0; k < j; ++k)
                if (records[total+k].from == r.from && records[total+k].to == r.to)
                    return 0;
        }
        total += sizes[bin];
    }
    return total == (size_t)header->count;
}

static PyObject *
read_numba_type_manager(PyObject *module, PyObject *args)
{
    (void)module;
#ifndef __linux__
    (void)args;
    PyErr_SetString(PyExc_TypeError, "pinned Linux manager ABI required");
    return NULL;
#else
    PyObject *dispatcher, *cpu_type, *native_type, *capsule;
    unsigned long long destructor_address;
    if (!PyArg_ParseTuple(args, "OOOOK:read_numba_type_manager", &dispatcher,
                          &cpu_type, &native_type, &capsule, &destructor_address))
        return NULL;
    if (sizeof(void *) != 8 || sizeof(int) != 4 ||
        sizeof(RepairConversion) != 12 || sizeof(RepairVectorHeader) != 24 ||
        !PyType_Check(cpu_type) || !PyType_Check(native_type) ||
        Py_TYPE(dispatcher) != (PyTypeObject *)cpu_type ||
        !PyObject_TypeCheck(dispatcher, (PyTypeObject *)native_type) ||
        !PyCapsule_IsValid(capsule, "*tm")) {
        PyErr_SetString(PyExc_TypeError, "qualified dispatcher and retained manager capsule required");
        return NULL;
    }
    PyTypeObject *base = (PyTypeObject *)native_type;
    if (base->tp_flags & Py_TPFLAGS_HEAPTYPE ||
        !(base->tp_flags & Py_TPFLAGS_IMMUTABLETYPE) ||
        strcmp(base->tp_name, "_dispatcher.Dispatcher") ||
        base->tp_basicsize != (Py_ssize_t)sizeof(RepairNumbaDispatcher) ||
        base->tp_itemsize || Py_TYPE(dispatcher)->tp_basicsize < base->tp_basicsize) {
        PyErr_SetString(PyExc_TypeError, "unsupported dispatcher manager layout");
        return NULL;
    }
    void *pointer = PyCapsule_GetPointer(capsule, "*tm");
    PyCapsule_Destructor destructor = PyCapsule_GetDestructor(capsule);
    void *context = PyCapsule_GetContext(capsule);
    const char *name = PyCapsule_GetName(capsule);
    RepairNumbaDispatcher original;
    memcpy(&original, dispatcher, sizeof(original));
    /* Reject a forged/repointed foreign pointer before dereferencing it. The
     * actual dispatcher must itself be independently construction-qualified. */
    if (pointer != original.type_manager || destructor == NULL || context != NULL ||
        (uintptr_t)destructor != (uintptr_t)destructor_address) {
        PyErr_SetString(PyExc_TypeError, "capsule differs from retained dispatch manager");
        return NULL;
    }
    RepairManagerHeader header;
    RepairConversion records[REPAIR_TM_RECORDS];
    size_t sizes[REPAIR_TM_BINS];
    /* No Python allocation or callable invocation while copying borrowed data. */
    if (!manager_copy(pointer, &header, records, sizes)) {
        PyErr_SetString(PyExc_TypeError, "unsupported native conversion population");
        return NULL;
    }
    PyObject *rows = PyTuple_New(header.count);
    PyObject *result = NULL;
    PyObject *destructor_owner = NULL;
    if (rows == NULL) return NULL;
    for (int i = 0; i < header.count; ++i) {
        PyObject *row = Py_BuildValue("(iii)", records[i].from, records[i].to,
                                      records[i].conversion);
        if (row == NULL) goto failed;
        PyTuple_SET_ITEM(rows, i, row);
    }
    destructor_owner = native_owner((void *)destructor, NULL);
    if (destructor_owner == NULL) goto failed;
    result = Py_BuildValue("{s:O,s:K,s:K,s:O}", "conversion_records", rows,
        "type_manager_address", (unsigned long long)(uintptr_t)pointer,
        "capsule_destructor_address", (unsigned long long)(uintptr_t)destructor,
        "capsule_destructor_owner", destructor_owner);
    if (result == NULL) goto failed;
    RepairNumbaDispatcher live;
    memcpy(&live, dispatcher, sizeof(live));
    if (Py_TYPE(dispatcher) != (PyTypeObject *)cpu_type ||
        live.type_manager != pointer || !PyCapsule_IsValid(capsule, "*tm") ||
        PyCapsule_GetPointer(capsule, "*tm") != pointer ||
        PyCapsule_GetDestructor(capsule) != destructor ||
        PyCapsule_GetContext(capsule) != context || PyCapsule_GetName(capsule) != name) {
        PyErr_SetString(PyExc_TypeError, "manager ownership changed during allocation");
        goto failed;
    }
    RepairManagerHeader current;
    memcpy(&current, pointer, sizeof(current));
    /* Compare only declared fields; C++ tail padding is not semantic data.
     * Reject vector header drift before following any old borrowed buffer. */
    if (current.count != header.count ||
        memcmp(current.bins, header.bins, sizeof(header.bins))) {
        PyErr_SetString(PyExc_TypeError, "conversion headers changed during allocation");
        goto failed;
    }
    size_t total = 0;
    for (size_t bin = 0; bin < REPAIR_TM_BINS; ++bin) {
        if (sizes[bin] && memcmp((void *)current.bins[bin].begin, records+total,
                                sizes[bin]*sizeof(RepairConversion))) {
            PyErr_SetString(PyExc_TypeError, "conversion rules changed during allocation");
            goto failed;
        }
        total += sizes[bin];
    }
    Py_DECREF(rows);
    Py_DECREF(destructor_owner);
    return result;
failed:
    Py_XDECREF(result);
    Py_XDECREF(destructor_owner);
    Py_DECREF(rows);
    return NULL;
#endif
}

static int
io_slot(PyObject *slots, const char *name, void *pointer, void *owner)
{
    PyObject *record = native_owner(pointer, owner);
    if (record == NULL) return -1;
    int result = PyDict_SetItemString(slots, name, record);
    Py_DECREF(record);
    return result;
}

static PyObject *
io_type_snapshot(PyTypeObject *type, void *owner)
{
    /* Static builtins keep tp_dict in interpreter state on CPython3.12.
     * Public accessor returns an owned reference and invokes no Python lookup. */
    PyObject *type_namespace = PyType_GetDict(type);
    PyObject *slots = NULL, *methods = NULL, *getsets = NULL, *members = NULL;
    PyObject *namespace = NULL, *result = NULL;
    if (type_namespace == NULL) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "native type dictionary absent");
        goto done;
    }
    if (!PyDict_CheckExact(type_namespace) || PyDict_Size(type_namespace) > 256) {
        PyErr_SetString(PyExc_TypeError, "native type dictionary exceeds its contract");
        goto done;
    }
    slots = PyDict_New(); methods = PyList_New(0); getsets = PyList_New(0);
    members = PyList_New(0);
    if (slots == NULL || methods == NULL || getsets == NULL || members == NULL) goto done;
#define IO_SLOT(field) if (io_slot(slots, #field, (void *)(uintptr_t)type->field, owner) < 0) goto done
    IO_SLOT(tp_dealloc); IO_SLOT(tp_getattr); IO_SLOT(tp_setattr); IO_SLOT(tp_repr);
    IO_SLOT(tp_hash); IO_SLOT(tp_call); IO_SLOT(tp_str); IO_SLOT(tp_getattro);
    IO_SLOT(tp_setattro); IO_SLOT(tp_traverse); IO_SLOT(tp_clear); IO_SLOT(tp_richcompare);
    IO_SLOT(tp_iter); IO_SLOT(tp_iternext); IO_SLOT(tp_descr_get); IO_SLOT(tp_descr_set);
    IO_SLOT(tp_init); IO_SLOT(tp_alloc); IO_SLOT(tp_new); IO_SLOT(tp_free);
    IO_SLOT(tp_is_gc); IO_SLOT(tp_del); IO_SLOT(tp_finalize); IO_SLOT(tp_vectorcall);
#undef IO_SLOT
#define IO_TABLE(table, field) if (io_slot(slots, #table "." #field, type->table ? (void *)(uintptr_t)type->table->field : NULL, owner) < 0) goto done
    IO_TABLE(tp_as_async, am_await); IO_TABLE(tp_as_async, am_aiter);
    IO_TABLE(tp_as_async, am_anext); IO_TABLE(tp_as_async, am_send);
    IO_TABLE(tp_as_buffer, bf_getbuffer); IO_TABLE(tp_as_buffer, bf_releasebuffer);
    IO_TABLE(tp_as_mapping, mp_length); IO_TABLE(tp_as_mapping, mp_subscript);
    IO_TABLE(tp_as_mapping, mp_ass_subscript);
    IO_TABLE(tp_as_sequence, sq_length); IO_TABLE(tp_as_sequence, sq_concat);
    IO_TABLE(tp_as_sequence, sq_repeat); IO_TABLE(tp_as_sequence, sq_item);
    IO_TABLE(tp_as_sequence, sq_ass_item); IO_TABLE(tp_as_sequence, sq_contains);
    IO_TABLE(tp_as_sequence, sq_inplace_concat); IO_TABLE(tp_as_sequence, sq_inplace_repeat);
    IO_TABLE(tp_as_number, nb_add); IO_TABLE(tp_as_number, nb_subtract);
    IO_TABLE(tp_as_number, nb_multiply); IO_TABLE(tp_as_number, nb_remainder);
    IO_TABLE(tp_as_number, nb_divmod); IO_TABLE(tp_as_number, nb_power);
    IO_TABLE(tp_as_number, nb_negative); IO_TABLE(tp_as_number, nb_positive);
    IO_TABLE(tp_as_number, nb_absolute); IO_TABLE(tp_as_number, nb_bool);
    IO_TABLE(tp_as_number, nb_invert); IO_TABLE(tp_as_number, nb_lshift);
    IO_TABLE(tp_as_number, nb_rshift); IO_TABLE(tp_as_number, nb_and);
    IO_TABLE(tp_as_number, nb_xor); IO_TABLE(tp_as_number, nb_or);
    IO_TABLE(tp_as_number, nb_int); IO_TABLE(tp_as_number, nb_float);
    IO_TABLE(tp_as_number, nb_inplace_add); IO_TABLE(tp_as_number, nb_inplace_subtract);
    IO_TABLE(tp_as_number, nb_inplace_multiply); IO_TABLE(tp_as_number, nb_inplace_remainder);
    IO_TABLE(tp_as_number, nb_inplace_power); IO_TABLE(tp_as_number, nb_inplace_lshift);
    IO_TABLE(tp_as_number, nb_inplace_rshift); IO_TABLE(tp_as_number, nb_inplace_and);
    IO_TABLE(tp_as_number, nb_inplace_xor); IO_TABLE(tp_as_number, nb_inplace_or);
    IO_TABLE(tp_as_number, nb_floor_divide); IO_TABLE(tp_as_number, nb_true_divide);
    IO_TABLE(tp_as_number, nb_inplace_floor_divide); IO_TABLE(tp_as_number, nb_inplace_true_divide);
    IO_TABLE(tp_as_number, nb_index); IO_TABLE(tp_as_number, nb_matrix_multiply);
    IO_TABLE(tp_as_number, nb_inplace_matrix_multiply);
#undef IO_TABLE
    if (type->tp_members != NULL) {
        int terminated = 0;
        for (int i = 0; i < 128; ++i) {
            PyMemberDef *definition = &type->tp_members[i];
            if (definition->name == NULL) { terminated = 1; break; }
            if (strnlen(definition->name, 256) == 256) {
                PyErr_SetString(PyExc_TypeError, "IO member name exceeds its declared bound");
                goto done;
            }
            PyObject *row = Py_BuildValue("{s:s,s:i,s:n,s:i}", "name", definition->name,
                "type", definition->type, "offset", definition->offset,
                "flags", definition->flags);
            if (row == NULL) goto done;
            int added = PyList_Append(members, row);
            Py_DECREF(row);
            if (added < 0) goto done;
        }
        if (!terminated) {
            PyErr_SetString(PyExc_TypeError, "IO member table lacks a bounded sentinel");
            goto done;
        }
    }
    if (type->tp_methods != NULL) {
        int terminated = 0;
        for (int i = 0; i < 128; ++i) {
            PyMethodDef *definition = &type->tp_methods[i];
            if (definition->ml_name == NULL) { terminated = 1; break; }
            if (strnlen(definition->ml_name, 256) == 256 || definition->ml_meth == NULL) {
                PyErr_SetString(PyExc_TypeError, "IO method table exceeds its declared bounds");
                goto done;
            }
            PyObject *binding = native_owner((void *)(uintptr_t)definition->ml_meth, owner);
            if (binding == NULL) goto done;
            PyObject *row = Py_BuildValue("{s:s,s:i,s:O}", "name", definition->ml_name,
                "flags", definition->ml_flags, "native", binding);
            Py_DECREF(binding);
            if (row == NULL) goto done;
            int added = PyList_Append(methods, row);
            Py_DECREF(row);
            if (added < 0) goto done;
        }
        if (!terminated) {
            PyErr_SetString(PyExc_TypeError, "IO method table lacks a bounded sentinel");
            goto done;
        }
    }
    if (type->tp_getset != NULL) {
        int terminated = 0;
        for (int i = 0; i < 128; ++i) {
            PyGetSetDef *definition = &type->tp_getset[i];
            if (definition->name == NULL) { terminated = 1; break; }
            if (strnlen(definition->name, 256) == 256) {
                PyErr_SetString(PyExc_TypeError, "IO getset name exceeds its declared bound");
                goto done;
            }
            PyObject *get = native_owner((void *)(uintptr_t)definition->get, owner);
            PyObject *set = native_owner((void *)(uintptr_t)definition->set, owner);
            if (get == NULL || set == NULL) { Py_XDECREF(get); Py_XDECREF(set); goto done; }
            PyObject *row = Py_BuildValue("{s:s,s:O,s:O,s:K}", "name", definition->name,
                "get", get, "set", set,
                "closure_address", (unsigned long long)(uintptr_t)definition->closure);
            Py_DECREF(get); Py_DECREF(set);
            if (row == NULL) goto done;
            int added = PyList_Append(getsets, row);
            Py_DECREF(row);
            if (added < 0) goto done;
        }
        if (!terminated) {
            PyErr_SetString(PyExc_TypeError, "IO getset table lacks a bounded sentinel");
            goto done;
        }
    }
    namespace = PyDict_Copy(type_namespace);
    if (namespace == NULL) goto done;
    result = Py_BuildValue("{s:O,s:O,s:O,s:O,s:O,s:O,s:k,s:n,s:n,s:n,s:n,s:n}",
        "type", (PyObject *)type, "bases", type->tp_bases, "mro", type->tp_mro,
        "namespace", namespace, "slots", slots, "methods", methods,
        "flags", type->tp_flags, "basicsize", type->tp_basicsize,
        "itemsize", type->tp_itemsize, "dictoffset", type->tp_dictoffset,
        "weaklistoffset", type->tp_weaklistoffset,
        "vectorcall_offset", type->tp_vectorcall_offset);
    if (result && PyDict_SetItemString(result, "getsets", getsets) < 0) Py_CLEAR(result);
    if (result && PyDict_SetItemString(result, "members", members) < 0) Py_CLEAR(result);
done:
    Py_XDECREF(type_namespace); Py_XDECREF(namespace); Py_XDECREF(slots); Py_XDECREF(methods); Py_XDECREF(getsets);
    Py_XDECREF(members);
    return result;
}
#endif

static PyObject *
read_io_type_bindings(PyObject *module, PyObject *args)
{
    (void)module;
#ifndef __linux__
    (void)args;
    PyErr_SetString(PyExc_TypeError, "IO native provenance requires qualified Linux");
    return NULL;
#else
    PyObject *io, *value;
    if (!PyArg_ParseTuple(args, "OO:read_io_type_bindings", &io, &value)) return NULL;
    if (sizeof(void *) != 8 || !PyModule_CheckExact(io) || Py_TYPE(value) != &PyType_Type) {
        PyErr_SetString(PyExc_TypeError, "exact Linux64 module and native IO type required");
        return NULL;
    }
    PyModuleDef *definition = PyModule_GetDef(io);
    if (definition == NULL) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "native IO module definition required");
        return NULL;
    }
    Dl_info definition_info, interpreter_info;
    if (!dladdr(definition, &definition_info) ||
        !dladdr(&PyType_Type, &interpreter_info) ||
        definition_info.dli_fbase == NULL ||
        definition_info.dli_fbase != interpreter_info.dli_fbase) {
        PyErr_SetString(PyExc_TypeError, "IO definition must belong to the loaded interpreter");
        return NULL;
    }
    const char *module_name = PyModule_GetName(io);
    if (module_name == NULL) return NULL;
    if (definition->m_name == NULL || strcmp(definition->m_name, "io") != 0 ||
        definition->m_size != (Py_ssize_t)sizeof(RepairIOState) ||
        strcmp(module_name, "_io") != 0) {
        PyErr_SetString(PyExc_TypeError, "IO module does not match the pinned native definition");
        return NULL;
    }
    RepairIOState *state = PyModule_GetState(io);
    if (state == NULL) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "native IO module state required");
        return NULL;
    }
    RepairIOState before;
    memcpy(&before, state, sizeof(before));
    PyTypeObject *type = (PyTypeObject *)value;
    const char *symbol = NULL;
    if (type == state->stringio) symbol = "StringIO";
    else if (type == state->textiobase) symbol = "_TextIOBase";
    else if (type == state->iobase) symbol = "_IOBase";
    /* initialized is an unused, zero-initialized field in this pinned source. */
    if (state->initialized != 0 || state->unsupported_operation == NULL || symbol == NULL ||
        PyDict_GetItemString(PyModule_GetDict(io), symbol) != value) {
        PyErr_SetString(PyExc_TypeError, "IO type differs from its native state or module slot");
        return NULL;
    }
    PyTypeObject *chain[] = {state->stringio, state->textiobase, state->iobase};
    const char *symbols[] = {"StringIO", "_TextIOBase", "_IOBase"};
    PyObject *snapshots = PyTuple_New(3), *origin = NULL, *result = NULL;
    if (snapshots == NULL) return NULL;
    Dl_info info;
    if (!dladdr(definition, &info) || info.dli_fname == NULL || info.dli_fbase == NULL) {
        PyErr_SetString(PyExc_TypeError, "IO module native library ownership is unresolved");
        goto done;
    }
    origin = native_owner(definition, NULL);
    if (origin == NULL) goto done;
    for (int i = 0; i < 3; ++i) {
        PyTypeObject *current = chain[i];
        PyTypeObject *base = i == 2 ? &PyBaseObject_Type : chain[i+1];
        if (current == NULL || Py_TYPE(current) != &PyType_Type ||
            PyDict_GetItemString(PyModule_GetDict(io), symbols[i]) != (PyObject *)current ||
            !(current->tp_flags & Py_TPFLAGS_IMMUTABLETYPE) ||
            !(current->tp_flags & Py_TPFLAGS_HEAPTYPE) ||
            current->tp_base != base || (current->tp_bases == NULL || !PyTuple_CheckExact(current->tp_bases)) ||
            PyTuple_GET_SIZE(current->tp_bases) != 1 ||
            PyTuple_GET_ITEM(current->tp_bases, 0) != (PyObject *)base ||
            (current->tp_mro == NULL || !PyTuple_CheckExact(current->tp_mro)) || PyTuple_GET_SIZE(current->tp_mro) != 4-i) {
            PyErr_SetString(PyExc_TypeError, "IO immutable native inheritance layout differs");
            goto done;
        }
        PyObject *owner = PyType_GetModule(current);
        if (owner == NULL) goto done;
        if (owner != io) {
            PyErr_SetString(PyExc_TypeError, "IO native type has a different defining module");
            goto done;
        }
        for (int j = i; j < 3; ++j) {
            if (PyTuple_GET_ITEM(current->tp_mro, j-i) != (PyObject *)chain[j]) {
                PyErr_SetString(PyExc_TypeError, "IO native MRO entry differs");
                goto done;
            }
        }
        if (PyTuple_GET_ITEM(current->tp_mro, 3-i) != (PyObject *)&PyBaseObject_Type) {
            PyErr_SetString(PyExc_TypeError, "IO native MRO object root differs");
            goto done;
        }
        PyObject *snapshot = io_type_snapshot(current, info.dli_fbase);
        if (snapshot == NULL) goto done;
        PyTuple_SET_ITEM(snapshots, i, snapshot);
    }
    result = Py_BuildValue("{s:O,s:s,s:O,s:O}", "defining_module", io,
        "requested_symbol", symbol, "module_definition_origin", origin,
        "native_types", snapshots);
    if (result && (PyModule_GetDef(io) != definition || PyModule_GetState(io) != state ||
        memcmp(state, &before, sizeof(before)) != 0)) {
        PyErr_SetString(PyExc_TypeError, "IO native module state changed during inspection");
        Py_CLEAR(result);
    }
    for (int i = 0; result && i < 3; ++i) {
        if (PyDict_GetItemString(PyModule_GetDict(io), symbols[i]) != (PyObject *)chain[i]) {
            PyErr_SetString(PyExc_TypeError, "IO alias changed during inspection");
            Py_CLEAR(result);
        }
    }
done:
    Py_XDECREF(origin); Py_DECREF(snapshots);
    return result;
#endif
}

/* Dynamic UnsupportedOperation is mutable, unlike the three IO heap types.
 * Export its actual state-owned identity, fixed native exception ancestry and
 * complete namespace/slot snapshots. This is inspection, never admission. */
static PyObject *
read_io_exception_bindings(PyObject *module, PyObject *args)
{
    (void)module;
#ifndef __linux__
    (void)args;
    PyErr_SetString(PyExc_TypeError, "IO native provenance requires qualified Linux");
    return NULL;
#else
    PyObject *io, *value;
    if (!PyArg_ParseTuple(args, "OO:read_io_exception_bindings", &io, &value)) return NULL;
    if (sizeof(void *) != 8 || !PyModule_CheckExact(io) || Py_TYPE(value) != &PyType_Type) {
        PyErr_SetString(PyExc_TypeError, "exact Linux64 module and native IO exception required");
        return NULL;
    }
    PyModuleDef *definition = PyModule_GetDef(io);
    if (definition == NULL) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "native IO module definition required");
        return NULL;
    }
    Dl_info origin_info, interpreter_info;
    const char *name = PyModule_GetName(io);
    if (name == NULL) return NULL;
    if (!dladdr(definition, &origin_info) || !dladdr(&PyType_Type, &interpreter_info) ||
        origin_info.dli_fbase == NULL || origin_info.dli_fbase != interpreter_info.dli_fbase ||
        definition->m_name == NULL || strcmp(definition->m_name, "io") != 0 ||
        definition->m_size != (Py_ssize_t)sizeof(RepairIOState) || strcmp(name, "_io") != 0) {
        PyErr_SetString(PyExc_TypeError, "IO exception definition differs from the pinned interpreter");
        return NULL;
    }
    RepairIOState *state = PyModule_GetState(io);
    if (state == NULL) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "native IO module state required");
        return NULL;
    }
    RepairIOState before;
    memcpy(&before, state, sizeof(before));
    if (state->initialized != 0 || value != state->unsupported_operation ||
        PyDict_GetItemString(PyModule_GetDict(io), "UnsupportedOperation") != value) {
        PyErr_SetString(PyExc_TypeError, "IO exception differs from its native state or alias");
        return NULL;
    }
    PyTypeObject *chain[] = {(PyTypeObject *)value, (PyTypeObject *)PyExc_OSError,
        (PyTypeObject *)PyExc_ValueError, (PyTypeObject *)PyExc_Exception,
        (PyTypeObject *)PyExc_BaseException};
    PyTypeObject *roots[] = {chain[0], chain[1], chain[2], chain[3], chain[4], &PyBaseObject_Type};
    /* Retain every type before allocating snapshot containers. */
    for (int i = 0; i < 5; ++i) Py_INCREF(chain[i]);
    PyObject *snapshots = NULL, *origin = NULL, *result = NULL;
    for (int i = 0; i < 5; ++i) {
        PyTypeObject *current = chain[i];
        PyTypeObject *base = i == 0 ? chain[1] : i < 3 ? chain[3] : i == 3 ? chain[4] : &PyBaseObject_Type;
        Py_ssize_t base_count = i == 0 ? 2 : 1;
        int first = i;
        Py_ssize_t mro_count = i == 0 ? 6 : i < 3 ? 4 : i == 3 ? 3 : 2;
        if (Py_TYPE(current) != &PyType_Type || current->tp_base != base ||
            (current->tp_bases == NULL || !PyTuple_CheckExact(current->tp_bases)) || PyTuple_GET_SIZE(current->tp_bases) != base_count ||
            PyTuple_GET_ITEM(current->tp_bases, 0) != (PyObject *)base ||
            (i == 0 && PyTuple_GET_ITEM(current->tp_bases, 1) != (PyObject *)chain[2]) ||
            (current->tp_mro == NULL || !PyTuple_CheckExact(current->tp_mro)) || PyTuple_GET_SIZE(current->tp_mro) != mro_count ||
            !(current->tp_flags & Py_TPFLAGS_BASE_EXC_SUBCLASS) ||
            (i == 0 && !(current->tp_flags & Py_TPFLAGS_HEAPTYPE))) {
            PyErr_SetString(PyExc_TypeError, "IO native exception inheritance layout differs");
            goto done;
        }
        for (Py_ssize_t j = 0; j < mro_count; ++j) {
            int index = i == 0 ? (int)j : j == 0 ? first : (i < 3 ? 2 + (int)j : i + (int)j);
            if (PyTuple_GET_ITEM(current->tp_mro, j) != (PyObject *)roots[index]) {
                PyErr_SetString(PyExc_TypeError, "IO native exception MRO entry differs");
                goto done;
            }
        }
    }
    snapshots = PyTuple_New(5);
    origin = native_owner(definition, interpreter_info.dli_fbase);
    if (snapshots == NULL || origin == NULL) goto done;
    for (int i = 0; i < 5; ++i) {
        PyObject *snapshot = io_type_snapshot(chain[i], interpreter_info.dli_fbase);
        if (snapshot == NULL) goto done;
        PyTuple_SET_ITEM(snapshots, i, snapshot);
    }
    result = Py_BuildValue("{s:O,s:s,s:O,s:O}", "defining_module", io,
        "requested_symbol", "UnsupportedOperation", "module_definition_origin", origin,
        "exception_types", snapshots);
    if (result && (PyModule_GetDef(io) != definition || PyModule_GetState(io) != state ||
        memcmp(state, &before, sizeof(before)) != 0 ||
        PyDict_GetItemString(PyModule_GetDict(io), "UnsupportedOperation") != value)) {
        PyErr_SetString(PyExc_TypeError, "IO native exception state changed during inspection");
        Py_CLEAR(result);
    }
done:
    Py_XDECREF(origin); Py_XDECREF(snapshots);
    for (int i = 0; i < 5; ++i) Py_DECREF(chain[i]);
    return result;
#endif
}

static PyMethodDef methods[] = {
    {"read_numpy_dispatch", read_numpy_dispatch, METH_VARARGS,
     "Read actual sealed NumPy callback bindings; never call them."},
    {"read_numba_entrypoint", read_numba_entrypoint, METH_VARARGS,
     "Read actual compiled closure/environment bindings without invocation."},
    {"read_numba_type_manager", read_numba_type_manager, METH_VARARGS,
     "Inspect qualified retained manager conversion rules without invocation."},
    {"read_numba_dispatch_table", read_numba_dispatch_table, METH_VARARGS,
     "Read actual native dispatch entries/signatures without invocation."},
    {"read_io_type_bindings", read_io_type_bindings, METH_VARARGS,
     "Read original native IO types, inheritance and loaded slot owners without invocation."},
    {"read_io_exception_bindings", read_io_exception_bindings, METH_VARARGS,
     "Read actual native IO exception identity, inheritance and slots without invocation."},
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
